//! **What a join took over the edge is what the host read** (`theorem_joins_took`), on any number
//! of GPUs.
//!
//! The unit that computes a fed output leaves a word in memory, right or wrong (`sources_left`).
//! `carried_words` is the valuation that says of each such output that word, and of every other
//! value nothing. What the seal says of a plan's facts (`reaching_values_ok`) holds under every
//! valuation, so under this one: the kept buffer, the outbox, the copy that a second GPU reads and
//! the port of the join in the next invocation all hold that word, since a copy is exact
//! (`meets_frame`) and nothing writes in between. The host's read (`reads_backed`) then says which
//! word it is. No result is asked to be right.
//!
//! **What it asks of a deployment**: that a unit which computes a fed output has promised a number
//! for it (`left::sources_promised`, which gives `sources_left`), and `sources_apart` (a unit that
//! computes something stores a fed output from its own body, and copies none). Both are facts of
//! the plans alone.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_holds::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_induct::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_present::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_reach::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_seal::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_top::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::evals::chain_safe;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::unit_step::*;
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
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::run::{read_of, *}; // `graph` has a `read_of` too
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::unit::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::named_holds::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::pre::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_proof::lemma_serve_invariant_after_invocations;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The word that a unit leaves
/// **Unit `u` of `st` left the word `t` as value `id`**: `t` is as long as the value, and each
/// place that the unit stores for it holds it at the unit's end.
#[verifier::opaque]
pub open spec fn left_word(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    id: ValueId,
    t: Tensor,
) -> bool {
    let (k, b, ev) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u]);
    &&& t.len() == (optimized_graph(d).lens)(id)
    &&& forall|o: int, pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && b.outputs[o].node == id.node && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) ==> (target_id(exit(ev), ev.args, st.names, b.outputs[o], pt) matches Some((x, e)) ==> x
            == id ==> 0 <= e < t.len() && view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt)
            == Some(Scalar::Finite(t[e])))
}

/// Unit `u` of invocation `k` computed value `id`.
#[verifier::opaque]
pub open spec fn computed_by(d: Deployment, r: Run, id: ValueId, k: int, u: int) -> bool {
    0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && defines(
        contract_of(d, r.invocations[k].plan, u),
        plan_unit(d, r.invocations[k].plan, u).binding,
        r.invocations[k].units[u],
        r.invocations[k].names,
        id,
    )
}

/// **Each unit that computes a fed output leaves one word for it, and that is a number.** It says
/// nothing of whether the word is the right one.
#[verifier::opaque]
pub open spec fn sources_left(cx: CodecEnv, d: Deployment, r: Run, a: TokenSources) -> bool {
    forall|id: ValueId, k: int, u: int| #[trigger]
        computed_by(d, r, id, k, u) && is_source(a, id.node) ==> exists|t: Tensor| #[trigger]
            left_word(cx, d, r.invocations[k], u, id, t)
}

/// **A unit that computes something stores a fed output from its own body**: only a unit that
/// computes nothing copies one. And a fed output is computed: it is no input of a client and no
/// weight.
#[verifier::opaque]
pub open spec fn sources_apart(d: Deployment, a: TokenSources) -> bool {
    &&& forall|q: nat, u: int, o: int|
        #![trigger contract_of(d, q, u).outputs[o]]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
            d,
            q,
            u,
        ).outputs.len() && !(contract_of(d, q, u).outputs[o].source is Body) && is_source(
            a,
            plan_unit(d, q, u).binding.outputs[o].node,
        ) ==> contract_of(d, q, u).body.len() == 0
    &&& forall|n: GraphNodeId| #[trigger]
        is_source(a, n) ==> !(optimized_graph(d).kinds[optimized_graph(
            d,
        ).nodes[n].op] is ClientInput) && !(optimized_graph(d).kinds[optimized_graph(
            d,
        ).nodes[n].op] is Weight)
}

/// Unit `u` of invocation `k` computed `id` and left `t` for it.
spec fn left_by(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    id: ValueId,
    k: int,
    u: int,
    t: Tensor,
) -> bool {
    computed_by(d, r, id, k, u) && left_word(cx, d, r.invocations[k], u, id, t)
}

/// Some unit left `t` for `id`.
spec fn was_left(cx: CodecEnv, d: Deployment, r: Run, id: ValueId, t: Tensor) -> bool {
    exists|k: int, u: int| #[trigger] left_by(cx, d, r, id, k, u, t)
}

/// `ws` has a word for each value that a unit left one for, and it is such a word.
#[verifier::opaque]
spec fn words_left(sn: ReadRun, ws: IMap<ValueId, Tensor>) -> bool {
    forall|id: ValueId|
        (#[trigger] ws.contains_key(id)) == (exists|t: Tensor| #[trigger]
            was_left(sn.sem.codecs, sn.d, sn.r, id, t)) && (ws.contains_key(id) ==> was_left(
            sn.sem.codecs,
            sn.d,
            sn.r,
            id,
            ws[id],
        ))
}

/// There are such words.
proof fn lemma_words_left(sn: ReadRun) -> (ws: IMap<ValueId, Tensor>)
    ensures
        words_left(sn, ws),
{
    let ws = IMap::new(
        |id: ValueId| exists|t: Tensor| #[trigger] was_left(sn.sem.codecs, sn.d, sn.r, id, t),
        |id: ValueId| choose|t: Tensor| #[trigger] was_left(sn.sem.codecs, sn.d, sn.r, id, t),
    );
    assert(words_left(sn, ws)) by {
        reveal(words_left);
        assert forall|id: ValueId| ws.contains_key(id) implies was_left(
            sn.sem.codecs,
            sn.d,
            sn.r,
            id,
            #[trigger] ws[id],
        ) by {
            let t = choose|t: Tensor| #[trigger] was_left(sn.sem.codecs, sn.d, sn.r, id, t);
            assert(ws[id] == t);
        }
    }
    ws
}

/// **The words as memory carries them**: of each fed output the word that its unit left (`ws`), of
/// a padding step zero, of all else nothing.
spec fn carried_words(sn: ReadRun, ws: IMap<ValueId, Tensor>) -> Env {
    IMap::new(
        |id: ValueId| instantiated(optimized_graph(sn.d), sn.r.step_graph, id),
        |id: ValueId|
            if is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step) {
                Outcome::Ok(zero_tensor((optimized_graph(sn.d).lens)(id)))
            } else if is_source(sn.a, id.node) && ws.contains_key(id) {
                Outcome::Ok(ws[id])
            } else {
                Outcome::Fault
            },
    )
}

/// One unit computes a value, in one invocation.
proof fn lemma_one_maker(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    id: ValueId,
    at: (int, int),
    at2: (int, int),
)
    requires
        serve_premises(pe, sem, d, r),
        computed_by(d, r, id, at.0, at.1) && computed_by(d, r, id, at2.0, at2.1),
    ensures
        at == at2,
{
    reveal(computed_by);
    let ((k, u), (k2, u2)) = (at, at2);
    lemma_defined_in_invocation(pe, sem, d, r, k, u, id);
    lemma_defined_in_invocation(pe, sem, d, r, k2, u2, id);
    lemma_pre_unique(pe, sem, d, r, k, k2, id.step);
    lemma_pre_invocation(pe, sem, d, r, k);
    assert(invocation_names_ok(evaluation_context_of(sem, d, r), d, r.invocations[k]));
}

/// The word left for a fed output is the one that its own unit left.
proof fn lemma_buffer_untouched(
    pe: SemanticsEnv,
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    id: ValueId,
    k: int,
    u: int,
)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r),
        sources_left(sn.sem.codecs, sn.d, sn.r, sn.a) && words_left(sn, ws),
        computed_by(sn.d, sn.r, id, k, u) && is_source(sn.a, id.node),
    ensures
        left_word(sn.sem.codecs, sn.d, sn.r.invocations[k], u, id, ws[id]),
        carried_words(sn, ws).contains_key(id) && carried_words(sn, ws)[id] == Outcome::Ok(ws[id]),
{
    let cx = sn.sem.codecs;
    reveal(computed_by);
    reveal(words_left);
    let t0 = choose|t: Tensor| #[trigger] left_word(cx, sn.d, sn.r.invocations[k], u, id, t);
    assert(left_word(cx, sn.d, sn.r.invocations[k], u, id, t0)) by {
        reveal(sources_left);
    }
    assert(left_by(cx, sn.d, sn.r, id, k, u, t0));
    assert(was_left(cx, sn.d, sn.r, id, t0));
    assert(ws.contains_key(id));
    let t = ws[id];
    assert(was_left(cx, sn.d, sn.r, id, t));
    let (k2, u2) = choose|k2: int, u2: int| #[trigger] left_by(cx, sn.d, sn.r, id, k2, u2, t);
    assert(left_by(cx, sn.d, sn.r, id, k2, u2, t));
    lemma_one_maker(pe, sn.sem, sn.d, sn.r, id, (k, u), (k2, u2));
    lemma_defined_in_invocation(pe, sn.sem, sn.d, sn.r, k, u, id);
    lemma_pre_not_pad(pe, sn.sem, sn.d, sn.r, k, id.step);
    lemma_pre_invocation(pe, sn.sem, sn.d, sn.r, k);
    assert(instantiated(optimized_graph(sn.d), sn.r.step_graph, id)) by {
        let (st, c, b) = (
            sn.r.invocations[k],
            contract_of(sn.d, sn.r.invocations[k].plan, u),
            plan_unit(sn.d, sn.r.invocations[k].plan, u).binding,
        );
        let ib = choose|ib: (int, int)|
            0 <= ib.0 < item_count(entry(st.units[u]), st.units[u].args, c) && 0 <= ib.1
                < c.body.len() && #[trigger] body_value_id(
                entry(st.units[u]),
                st.units[u].args,
                st.names,
                b,
                ib.0,
                ib.1,
            ) == Some(id);
        assert(st.units[u].args == st.args);
        assert(body_value_id(entry(st.units[u]), st.args, st.names, b, ib.0, ib.1) == Some(id));
    }
}

// ---------------------------------------------------------------- From the run's own valuation
/// A stored fact that holds under `e1` holds under `e2`, if each of its places does.
proof fn lemma_holds_from(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    vt: (View, TargetName),
    e1: Env,
    e2: Env,
)
    requires
        holds(cx, m, args, names, MemAssert::Stores { view: vt.0, target: vt.1 }, e1),
        forall|pt: Point|
            point_ok(m, args, vt.0, pt) && #[trigger] stores_at(
                cx,
                m,
                args,
                names,
                vt.0,
                vt.1,
                e1,
                pt,
            ) ==> stores_at(cx, m, args, names, vt.0, vt.1, e2, pt),
    ensures
        holds(cx, m, args, names, MemAssert::Stores { view: vt.0, target: vt.1 }, e2),
{
    let (v, t) = vt;
    let a = MemAssert::Stores { view: v, target: t };
    match a {
        MemAssert::Stores { view, target } => {
            assert(view == v && target == t);
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, view.rank, view.bounds) implies guards_defined(
                m,
                args,
                pt,
                view.guards,
            ) && (guards_hold(m, args, pt, view.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                view,
                target,
                e2,
                pt,
            )) by {
                if guards_hold(m, args, pt, view.guards) {
                    assert(point_ok(m, args, v, pt));
                    lemma_holds_stores(cx, m, args, names, v, t, e1, pt);
                }
            }
        },
        _ => {},
    }
}

/// A fact that names no fed output holds under `carried_words`, if it holds under a valuation of
/// the run: it says no more than which values are named.
proof fn lemma_says_nothing(
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    m: Mem,
    args: Args,
    names: Names,
    vt: (View, TargetName),
    known: (Marks, Env),
)
    requires
        explains_named(evaluation_context_of(sn.sem, sn.d, sn.r), known.0, known.1),
        holds(
            sn.sem.codecs,
            m,
            args,
            names,
            MemAssert::Stores { view: vt.0, target: vt.1 },
            known.1,
        ),
        !is_source(sn.a, vt.1.node),
    ensures
        holds(
            sn.sem.codecs,
            m,
            args,
            names,
            MemAssert::Stores { view: vt.0, target: vt.1 },
            carried_words(sn, ws),
        ),
{
    let (cx, v, t) = (sn.sem.codecs, vt.0, vt.1);
    let (mk, env) = known;
    let e2 = carried_words(sn, ws);
    assert forall|pt: Point|
        point_ok(m, args, v, pt) && #[trigger] stores_at(
            cx,
            m,
            args,
            names,
            v,
            t,
            env,
            pt,
        ) implies stores_at(cx, m, args, names, v, t, e2, pt) by {
        let (id, e) = target_id(m, args, names, t, pt)->0;
        assert(env.contains_key(id));
        assert(node_ok_named(evaluation_context_of(sn.sem, sn.d, sn.r), mk, env, id)) by {
            reveal(explains_named);
        }
        reveal(has_a_number);
    }
    lemma_holds_from(cx, m, args, names, vt, env, e2);
}

/// `carried_words` fits the flat world: it asks of a value its length, and zero at a padding step.
proof fn lemma_carried_sized(sn: ReadRun, ws: IMap<ValueId, Tensor>)
    requires
        words_left(sn, ws),
    ensures
        explains(flat_world(sn.sem, sn.d, sn.r, None), ISet::full(), carried_words(sn, ws)),
{
    let env = carried_words(sn, ws);
    assert forall|id: ValueId| #[trigger] env.contains_key(id) implies {
        &&& instantiated(optimized_graph(sn.d), sn.r.step_graph, id)
        &&& env[id] is Ok ==> ok_value(env[id]).len() == (optimized_graph(sn.d).lens)(id)
        &&& is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step) ==> env[id] == Outcome::Ok(
            zero_tensor((optimized_graph(sn.d).lens)(id)),
        )
    } by {
        reveal(words_left);
        if env[id] is Ok && !is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step) {
            let t = ws[id];
            assert(was_left(sn.sem.codecs, sn.d, sn.r, id, t));
            let (k, u) = choose|k: int, u: int| #[trigger]
                left_by(sn.sem.codecs, sn.d, sn.r, id, k, u, t);
            assert(left_by(sn.sem.codecs, sn.d, sn.r, id, k, u, t));
            reveal(left_word);
        }
    }
    lemma_flat_explained(sn.sem, sn.d, sn.r, None, env);
}

// ---------------------------------------------------------------- One invocation
/// What the proof takes of invocation `k`: the core's premises of it, and its units' outputs under
/// the run's own valuation.
#[verifier::opaque]
pub(super) open(super) spec fn invocation_known(sem: Sem, d: Deployment, r: Run, k: int) -> bool {
    let (w, st, env1) = (
        evaluation_context_of(sem, d, r),
        r.invocations[k],
        run_env(sem, d, r, (k + 1) as nat),
    );
    &&& 0 <= k < r.invocations.len() && reach_invocation(w, d, st) && reaching_values_ok(d)
    &&& explains_named(w, run_marks(sem, d, r), env1)
    &&& outputs_before(sem.codecs, d, st, env1, st.units.len() as int)
    &&& pads_present(w, env1)
    &&& forall|n: nat|
        #![trigger st.units[n as int]]
        n < st.units.len() ==> {
            let (c, b, ev) = (
                contract_of(d, st.plan, n as int),
                plan_unit(d, st.plan, n as int).binding,
                st.units[n as int],
            );
            binding_ok(w, c, b, ev.args, st.names, entry(ev)) && words_stable(c, b, ev)
                && all_int_pre(c, ev)
        }
}

pub(super) proof fn lemma_invocation_known(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        serve_premises(pe, sem, d, r) && k < r.invocations.len(),
    ensures
        invocation_known(sem, d, r, k as int),
{
    let (w, st, env0, mk) = (
        evaluation_context_of(sem, d, r),
        r.invocations[k as int],
        run_env(sem, d, r, k),
        run_marks(sem, d, r),
    );
    lemma_serve_invariant_after_invocations(pe, sem, d, r, k);
    lemma_serve_invariant_after_invocations(pe, sem, d, r, k + 1);
    lemma_compose_ready(pe, sem, d, r, k);
    lemma_run_env_pads(pe, sem, d, r, k);
    lemma_run_env_pads(pe, sem, d, r, k + 1);
    lemma_world_fields(sem, d, r);
    assert(sem_of(w) == sem);
    lemma_seal_gives(w, d, st, mk, env0);
    lemma_seal_units(w, d, st, env0);
    lemma_invariant_after_units(w, d, st, mk, env0, st.units.len());
    lemma_run_env_succ(sem, d, r, k);
    lemma_inv_explains(sem, d, r, k + 1);
    reveal(invocation_known);
}

/// **Unit `n` leaves what it stores of fed outputs as the words that are carried**, if it found
/// them so.
proof fn lemma_unit_carries(
    pe: SemanticsEnv,
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    k: int,
    n: nat,
)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_left(sn.sem.codecs, sn.d, sn.r, sn.a)
            && words_left(sn, ws) && sources_apart(sn.d, sn.a),
        invocation_known(sn.sem, sn.d, sn.r, k) && n < sn.r.invocations[k].units.len(),
        unit_inputs_stored(
            sn.sem.codecs,
            sn.d,
            sn.r.invocations[k],
            carried_words(sn, ws),
            n as int,
        ),
    ensures
        outputs_hold(
            sn.sem.codecs,
            exit(sn.r.invocations[k].units[n as int]),
            sn.r.invocations[k].args,
            sn.r.invocations[k].names,
            contract_of(sn.d, sn.r.invocations[k].plan, n as int),
            plan_unit(sn.d, sn.r.invocations[k].plan, n as int).binding,
            carried_words(sn, ws),
        ),
{
    reveal(invocation_known);
    let (w, st, cx, env, u) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        sn.r.invocations[k],
        sn.sem.codecs,
        carried_words(sn, ws),
        n as int,
    );
    let (c, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    let env1 = run_env(sn.sem, sn.d, sn.r, (k + 1) as nat);
    assert(ev.args == st.args && event_chain_ok(ev));
    assert(outputs_hold(cx, exit(ev), st.args, st.names, c, un.binding, env1));
    if c.body.len() == 0 {
        lemma_copies_carry(pe, sn, ws, k, n);
    } else {
        assert forall|o: int| 0 <= o < c.outputs.len() implies holds(
            cx,
            exit(ev),
            st.args,
            st.names,
            MemAssert::Stores { view: #[trigger] c.outputs[o].view, target: un.binding.outputs[o] },
            env,
        ) by {
            let (v, t) = (c.outputs[o].view, un.binding.outputs[o]);
            assert(holds(
                cx,
                exit(ev),
                st.args,
                st.names,
                MemAssert::Stores { view: v, target: t },
                env1,
            ));
            if is_source(sn.a, t.node) {
                assert(c.outputs[o].source is Body) by {
                    reveal(sources_apart);
                    assert(contract_of(sn.d, st.plan, u).outputs[o] == c.outputs[o]
                        && st.units.len() == sn.d.plans[st.plan as int].units.len());
                }
                lemma_made_carries(pe, sn, ws, k, u, o);
            } else {
                lemma_says_nothing(
                    sn,
                    ws,
                    exit(ev),
                    st.args,
                    st.names,
                    (v, t),
                    (run_marks(sn.sem, sn.d, sn.r), env1),
                );
            }
        }
    }
}

/// A unit that copies: through the core's unit step, in the world whose values have no inputs.
proof fn lemma_copies_carry(
    pe: SemanticsEnv,
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    k: int,
    n: nat,
)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && words_left(sn, ws) && invocation_known(
            sn.sem,
            sn.d,
            sn.r,
            k,
        ) && n < sn.r.invocations[k].units.len(),
        contract_of(sn.d, sn.r.invocations[k].plan, n as int).body.len() == 0,
        unit_inputs_stored(
            sn.sem.codecs,
            sn.d,
            sn.r.invocations[k],
            carried_words(sn, ws),
            n as int,
        ),
    ensures
        outputs_hold(
            sn.sem.codecs,
            exit(sn.r.invocations[k].units[n as int]),
            sn.r.invocations[k].args,
            sn.r.invocations[k].names,
            contract_of(sn.d, sn.r.invocations[k].plan, n as int),
            plan_unit(sn.d, sn.r.invocations[k].plan, n as int).binding,
            carried_words(sn, ws),
        ),
{
    reveal(invocation_known);
    let (w, st, env, u) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        sn.r.invocations[k],
        carried_words(sn, ws),
        n as int,
    );
    let (c, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    let f = flat_world(sn.sem, sn.d, sn.r, None);
    lemma_flat_fields(sn.sem, sn.d, sn.r, None);
    assert(ev.args == st.args && event_chain_ok(ev));
    lemma_world_fields(sn.sem, sn.d, sn.r);
    assert(meets_frame(c, sn.sem.codecs, ev)) by {
        lemma_pre_unit(pe, sn.sem, sn.d, sn.r, k, u);
    }
    assert(pads_present(w, env));
    lemma_inputs_of_stored(w, sn.d, st, env, env, u);
    lemma_carried_sized(sn, ws);
    lemma_binding_flat(sn, None, c, un.binding, ev.args, st.names, entry(ev));
    assert forall|id: ValueId| !#[trigger] defines(c, un.binding, ev, st.names, id) by {}
    lemma_unit_step(f, un, c, ev, st.names, ISet::full(), env);
    assert(extend(f, un, c, ev, st.names, env) =~= env);
}

/// The events of a unit that kept to its bytes are safe one after another.
proof fn lemma_kept_safe(k: KernelContract, cx: CodecEnv, ev: UnitEvent)
    requires
        event_chain_ok(ev) && meets_frame(k, cx, ev) && all_int_pre(k, ev),
    ensures
        chain_safe(k, ev),
{
    reveal(meets_frame);
}

/// The value that a computed output names for item `pt[0]`, at the memory at which the binding
/// holds: the unit's own body node, at element `pt[2]`.
proof fn lemma_value_in(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    at: (int, Point),
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= at.0 < k.outputs.len() && k.outputs[at.0].source is Body,
        at.1.len() >= 3 && 0 <= at.1[0] < item_count(m, args, k),
    ensures
        ({
            let (o, pt) = at;
            let bi = k.outputs[o].source->Body_0 as int;
            &&& bi < k.body.len() && b.outputs[o].node == b.body_nodes[bi] && b.outputs[o].element
                == elem_affine()
            &&& body_value_id(m, args, names, b, pt[0], bi) matches Some(id) && target_id(
                m,
                args,
                names,
                b.outputs[o],
                pt,
            ) == Some((id, pt[2]))
        }),
{
    let (o, pt) = at;
    let bi = k.outputs[o].source->Body_0 as int;
    lemma_bok_out_follows(w, k, b, args, names, m, o);
    lemma_bok_inst(w, k, b, args, names, m, pt[0], bi);
    lemma_body_id_step(m, args, names, b, pt[0], bi);
    lemma_target_item(m, args, names, b, bi, b.outputs[o], pt);
}

/// **Which value stands at a point of a computed output**, at the unit's end: that of item `pt[0]`,
/// at element `pt[2]`.
pub(super) proof fn lemma_out_value(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    o: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)) && chain_safe(k, ev) && words_stable(
            k,
            b,
            ev,
        ),
        0 <= o < k.outputs.len() && k.outputs[o].source is Body && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ),
    ensures
        pt.len() >= 3 && 0 <= pt[0] < item_count(entry(ev), ev.args, k) && pt[1] == 0,
        ({
            let bi = k.outputs[o].source->Body_0 as int;
            &&& bi < k.body.len() && b.outputs[o].node == b.body_nodes[bi]
            &&& body_value_id(entry(ev), ev.args, names, b, pt[0], bi) matches Some(id)
                && target_id(exit(ev), ev.args, names, b.outputs[o], pt) == Some((id, pt[2]))
        }),
{
    let (m, args) = (entry(ev), ev.args);
    lemma_out_item(w, k, b, ev, names, o, pt);
    assert(output_member_ids(m, args, names, k, b, o, pt[0]).len() == 1);
    lemma_value_in(w, k, b, args, names, m, (o, pt));
    lemma_out_stable(k, b, ev, o, pt);
    lemma_target_mems(m, exit(ev), args, names, b.outputs[o], pt);
}

/// A place where a unit stores what it computes is one of an item, and that item computed the value
/// that the place is named by.
proof fn lemma_out_defined(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    o: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)) && chain_safe(k, ev) && words_stable(
            k,
            b,
            ev,
        ),
        0 <= o < k.outputs.len() && k.outputs[o].source is Body && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ),
    ensures
        target_id(exit(ev), ev.args, names, b.outputs[o], pt) matches Some((id, e)) && defines(
            k,
            b,
            ev,
            names,
            id,
        ),
{
    lemma_out_value(w, k, b, ev, names, o, pt);
    let ib = (pt[0], k.outputs[o].source->Body_0 as int);
    assert(body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) is Some);
}

/// The value that a target names is of the target's node.
proof fn lemma_target_node(m: Mem, args: Args, names: Names, t: TargetName, pt: Point)
    ensures
        target_id(m, args, names, t, pt) matches Some((id, e)) ==> id.node == t.node,
{
}

/// Which value stands at a point of a computed output: one that the unit computed, of the output's
/// node.
proof fn lemma_made_value(pe: SemanticsEnv, sn: ReadRun, at: (int, int, int), pt: Point)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && invocation_known(sn.sem, sn.d, sn.r, at.0),
        0 <= at.1 < sn.r.invocations[at.0].units.len() && 0 <= at.2 < contract_of(
            sn.d,
            sn.r.invocations[at.0].plan,
            at.1,
        ).outputs.len(),
        contract_of(sn.d, sn.r.invocations[at.0].plan, at.1).outputs[at.2].source is Body,
        point_ok(
            exit(sn.r.invocations[at.0].units[at.1]),
            sn.r.invocations[at.0].args,
            contract_of(sn.d, sn.r.invocations[at.0].plan, at.1).outputs[at.2].view,
            pt,
        ),
    ensures
        sn.r.invocations[at.0].units[at.1].args == sn.r.invocations[at.0].args,
        ({
            let (st, t) = (
                sn.r.invocations[at.0],
                plan_unit(sn.d, sn.r.invocations[at.0].plan, at.1).binding.outputs[at.2],
            );
            target_id(exit(st.units[at.1]), st.args, st.names, t, pt) matches Some((id, e))
                && id.node == t.node && computed_by(sn.d, sn.r, id, at.0, at.1)
        }),
{
    let (k, u, o) = at;
    let (w, st) = (evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[k]);
    let (c, b, ev) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u).binding,
        st.units[u],
    );
    lemma_unit_known(pe, sn, k, u);
    // `binding_ok_opaque` is handed on unopened: open, each call would prove it anew.
    assert(binding_ok_opaque(w, c, b, ev.args, st.names, entry(ev))) by {
        reveal(binding_ok_opaque);
    }
    lemma_kept_safe(c, w.codecs, ev);
    lemma_out_defined(w, c, b, ev, st.names, o, pt);
    lemma_target_node(exit(ev), st.args, st.names, b.outputs[o], pt);
    reveal(computed_by);
}

/// `left_word`, at one point of output `at.1` of unit `at.0`, where element `v.1` of value `v.0`
/// stands.
proof fn lemma_word_there(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    at: (int, int),
    v: (ValueId, int),
    word: Tensor,
    pt: Point,
)
    requires
        left_word(cx, d, st, at.0, v.0, word) && st.units[at.0].args == st.args,
        0 <= at.1 < contract_of(d, st.plan, at.0).outputs.len() && plan_unit(
            d,
            st.plan,
            at.0,
        ).binding.outputs[at.1].node == v.0.node,
        point_ok(
            exit(st.units[at.0]),
            st.args,
            contract_of(d, st.plan, at.0).outputs[at.1].view,
            pt,
        ),
        target_id(
            exit(st.units[at.0]),
            st.args,
            st.names,
            plan_unit(d, st.plan, at.0).binding.outputs[at.1],
            pt,
        ) == Some(v),
    ensures
        0 <= v.1 < word.len(),
        view_scalar(
            cx,
            exit(st.units[at.0]),
            st.args,
            contract_of(d, st.plan, at.0).outputs[at.1].view,
            pt,
        ) == Some(Scalar::Finite(word[v.1])),
{
    reveal(left_word);
    let (k, b, ev) = (
        contract_of(d, st.plan, at.0),
        plan_unit(d, st.plan, at.0).binding,
        st.units[at.0],
    );
    let view = k.outputs[at.1].view;
    // Each conclusion by its name: put together by the solver alone, the same proof costs 36 times
    // as much.
    assert(point_ok(exit(ev), ev.args, view, pt));
    assert(target_id(exit(ev), ev.args, st.names, b.outputs[at.1], pt) == Some(v));
    assert(0 <= v.1 < word.len());
    assert(view_scalar(cx, exit(ev), ev.args, view, pt) == Some(Scalar::Finite(word[v.1])));
}

/// One place of an output of the unit that computes it: it holds the word that is carried.
proof fn lemma_made_point(
    pe: SemanticsEnv,
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    at: (int, int, int),
    pt: Point,
)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_left(sn.sem.codecs, sn.d, sn.r, sn.a)
            && words_left(sn, ws) && invocation_known(sn.sem, sn.d, sn.r, at.0),
        0 <= at.1 < sn.r.invocations[at.0].units.len() && 0 <= at.2 < contract_of(
            sn.d,
            sn.r.invocations[at.0].plan,
            at.1,
        ).outputs.len(),
        contract_of(sn.d, sn.r.invocations[at.0].plan, at.1).outputs[at.2].source is Body
            && is_source(
            sn.a,
            plan_unit(sn.d, sn.r.invocations[at.0].plan, at.1).binding.outputs[at.2].node,
        ),
        point_ok(
            exit(sn.r.invocations[at.0].units[at.1]),
            sn.r.invocations[at.0].args,
            contract_of(sn.d, sn.r.invocations[at.0].plan, at.1).outputs[at.2].view,
            pt,
        ),
    ensures
        stores_at(
            sn.sem.codecs,
            exit(sn.r.invocations[at.0].units[at.1]),
            sn.r.invocations[at.0].args,
            sn.r.invocations[at.0].names,
            contract_of(sn.d, sn.r.invocations[at.0].plan, at.1).outputs[at.2].view,
            plan_unit(sn.d, sn.r.invocations[at.0].plan, at.1).binding.outputs[at.2],
            carried_words(sn, ws),
            pt,
        ),
{
    let (k, u, o) = at;
    let (st, m) = (sn.r.invocations[k], exit(sn.r.invocations[k].units[u]));
    let (c, b) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u).binding);
    lemma_made_value(pe, sn, at, pt);
    let (id, e) = target_id(m, st.args, st.names, b.outputs[o], pt)->0;
    lemma_buffer_untouched(pe, sn, ws, id, k, u);
    lemma_word_there(sn.sem.codecs, sn.d, st, (u, o), (id, e), ws[id], pt);
}

/// What `invocation_known` says of unit `u` alone.
proof fn lemma_unit_lines(sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        invocation_known(sem, d, r, k) && 0 <= u < r.invocations[k].units.len(),
    ensures
        ({
            let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
            let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
            binding_ok(evaluation_context_of(sem, d, r), c, b, ev.args, st.names, entry(ev))
                && words_stable(c, b, ev) && all_int_pre(c, ev)
        }),
{
    reveal(invocation_known);
    assert(r.invocations[k].units[u as nat as int] == r.invocations[k].units[u]);
}

/// The invocation's own premises, out of `invocation_known`.
proof fn lemma_invocation_reached(sem: Sem, d: Deployment, r: Run, k: int)
    requires
        invocation_known(sem, d, r, k),
    ensures
        0 <= k < r.invocations.len() && reach_invocation(
            evaluation_context_of(sem, d, r),
            d,
            r.invocations[k],
        ),
{
    reveal(invocation_known);
}

/// The shape of the invocation that unit `u` stands in. Of the invocation alone: what is known of
/// each unit's binding is not in this query.
proof fn lemma_unit_shape(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int)
    requires
        reach_invocation(w, d, st) && 0 <= u < st.units.len(),
    ensures
        st.plan < d.plans.len() && st.units.len() == d.plans[st.plan as int].units.len(),
        st.units[u].args == st.args && event_chain_ok(st.units[u]),
{
}

/// `invocation_known`, of one unit.
pub(super) proof fn lemma_unit_known(pe: SemanticsEnv, sn: ReadRun, k: int, u: int)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && invocation_known(sn.sem, sn.d, sn.r, k) && 0 <= u
            < sn.r.invocations[k].units.len(),
    ensures
        ({
            let (w, st) = (evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[k]);
            let (c, b, ev) = (
                contract_of(sn.d, st.plan, u),
                plan_unit(sn.d, st.plan, u).binding,
                st.units[u],
            );
            &&& st.plan < sn.d.plans.len() && st.units.len()
                == sn.d.plans[st.plan as int].units.len()
            &&& w.codecs == sn.sem.codecs && 0 <= k < sn.r.invocations.len() && ev.args == st.args
                && event_chain_ok(ev)
            &&& binding_ok(w, c, b, ev.args, st.names, entry(ev)) && words_stable(c, b, ev)
                && all_int_pre(c, ev) && meets_frame(c, w.codecs, ev)
        }),
{
    lemma_unit_lines(sn.sem, sn.d, sn.r, k, u);
    lemma_invocation_reached(sn.sem, sn.d, sn.r, k);
    lemma_unit_shape(evaluation_context_of(sn.sem, sn.d, sn.r), sn.d, sn.r.invocations[k], u);
    lemma_world_fields(sn.sem, sn.d, sn.r);
    lemma_pre_unit(pe, sn.sem, sn.d, sn.r, k, u);
}

/// An output of the unit that computes it.
proof fn lemma_made_carries(
    pe: SemanticsEnv,
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    k: int,
    u: int,
    o: int,
)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_left(sn.sem.codecs, sn.d, sn.r, sn.a)
            && words_left(sn, ws),
        invocation_known(sn.sem, sn.d, sn.r, k) && 0 <= u < sn.r.invocations[k].units.len() && 0
            <= o < contract_of(sn.d, sn.r.invocations[k].plan, u).outputs.len(),
        contract_of(sn.d, sn.r.invocations[k].plan, u).outputs[o].source is Body && is_source(
            sn.a,
            plan_unit(sn.d, sn.r.invocations[k].plan, u).binding.outputs[o].node,
        ),
        holds(
            sn.sem.codecs,
            exit(sn.r.invocations[k].units[u]),
            sn.r.invocations[k].args,
            sn.r.invocations[k].names,
            MemAssert::Stores {
                view: contract_of(sn.d, sn.r.invocations[k].plan, u).outputs[o].view,
                target: plan_unit(sn.d, sn.r.invocations[k].plan, u).binding.outputs[o],
            },
            run_env(sn.sem, sn.d, sn.r, (k + 1) as nat),
        ),
    ensures
        holds(
            sn.sem.codecs,
            exit(sn.r.invocations[k].units[u]),
            sn.r.invocations[k].args,
            sn.r.invocations[k].names,
            MemAssert::Stores {
                view: contract_of(sn.d, sn.r.invocations[k].plan, u).outputs[o].view,
                target: plan_unit(sn.d, sn.r.invocations[k].plan, u).binding.outputs[o],
            },
            carried_words(sn, ws),
        ),
{
    let (st, cx) = (sn.r.invocations[k], sn.sem.codecs);
    let vt = (
        contract_of(sn.d, st.plan, u).outputs[o].view,
        plan_unit(sn.d, st.plan, u).binding.outputs[o],
    );
    let (m, e1, e2) = (
        exit(st.units[u]),
        run_env(sn.sem, sn.d, sn.r, (k + 1) as nat),
        carried_words(sn, ws),
    );
    assert forall|pt: Point|
        point_ok(m, st.args, vt.0, pt) && #[trigger] stores_at(
            cx,
            m,
            st.args,
            st.names,
            vt.0,
            vt.1,
            e1,
            pt,
        ) implies stores_at(cx, m, st.args, st.names, vt.0, vt.1, e2, pt) by {
        lemma_made_point(pe, sn, ws, (k, u, o), pt);
    }
    lemma_holds_from(cx, m, st.args, st.names, vt, e1, e2);
}

/// What the seal says of an invocation, for any valuation: once the units before `n` left their
/// outputs, unit `n` finds its inputs, and after the last one the exit holds.
proof fn lemma_reached_at(w: EvaluationContext, d: Deployment, st: PlanInvocation, env: Env, n: nat)
    requires
        reach_premises(d, w, st, env) && reaching_values_ok(d) && n <= st.units.len(),
        outputs_before(w.codecs, d, st, env, n as int),
    ensures
        n < st.units.len() ==> unit_inputs_stored(w.codecs, d, st, env, n as int),
        n == st.units.len() ==> exit_holds(w.codecs, d, st, env),
{
}

/// `reach_premises` of invocation `k`, from its entry.
proof fn lemma_invocation_reach(sn: ReadRun, k: int, env: Env)
    requires
        invocation_known(sn.sem, sn.d, sn.r, k) && entry_holds(
            sn.sem.codecs,
            sn.d,
            sn.r.invocations[k],
            env,
        ),
    ensures
        reach_premises(sn.d, evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[k], env)
            && reaching_values_ok(sn.d),
{
    lemma_world_fields(sn.sem, sn.d, sn.r);
    reveal(invocation_known);
}

/// Before the first unit there is no output.
proof fn lemma_outputs_none(cx: CodecEnv, d: Deployment, st: PlanInvocation, env: Env)
    ensures
        outputs_before(cx, d, st, env, 0),
{
}

/// One unit more.
proof fn lemma_outputs_next(cx: CodecEnv, d: Deployment, st: PlanInvocation, env: Env, m: nat)
    requires
        outputs_before(cx, d, st, env, m as int),
        outputs_hold(
            cx,
            exit(st.units[m as int]),
            st.args,
            st.names,
            contract_of(d, st.plan, m as int),
            plan_unit(d, st.plan, m as int).binding,
            env,
        ),
    ensures
        outputs_before(cx, d, st, env, m as int + 1),
{
}

/// **An invocation that finds the fed outputs as the words that are carried leaves them so, and
/// each of its units finds them so.**
proof fn lemma_invocation_carries(
    pe: SemanticsEnv,
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    k: int,
    n: nat,
)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_left(sn.sem.codecs, sn.d, sn.r, sn.a)
            && words_left(sn, ws) && sources_apart(sn.d, sn.a),
        invocation_known(sn.sem, sn.d, sn.r, k) && n <= sn.r.invocations[k].units.len(),
        entry_holds(sn.sem.codecs, sn.d, sn.r.invocations[k], carried_words(sn, ws)),
    ensures
        outputs_before(sn.sem.codecs, sn.d, sn.r.invocations[k], carried_words(sn, ws), n as int),
        n < sn.r.invocations[k].units.len() ==> unit_inputs_stored(
            sn.sem.codecs,
            sn.d,
            sn.r.invocations[k],
            carried_words(sn, ws),
            n as int,
        ),
        n == sn.r.invocations[k].units.len() ==> exit_holds(
            sn.sem.codecs,
            sn.d,
            sn.r.invocations[k],
            carried_words(sn, ws),
        ),
    decreases n,
{
    // `invocation_known` is handed on unopened: open, each call would prove it anew.
    let (w, st, env) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        sn.r.invocations[k],
        carried_words(sn, ws),
    );
    if n == 0 {
        lemma_outputs_none(sn.sem.codecs, sn.d, st, env);
    } else {
        let m = (n - 1) as nat;
        lemma_invocation_carries(pe, sn, ws, k, m);
        lemma_unit_carries(pe, sn, ws, k, m);
        lemma_outputs_next(sn.sem.codecs, sn.d, st, env, m);
    }
    lemma_world_fields(sn.sem, sn.d, sn.r);
    lemma_invocation_reach(sn, k, env);
    lemma_reached_at(w, sn.d, st, env, n);
}

// ---------------------------------------------------------------- The run
/// Invocation `k` finds the words that are carried, if each invocation before it left them.
proof fn lemma_entry_carries(pe: SemanticsEnv, sn: ReadRun, ws: IMap<ValueId, Tensor>, k: nat)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_apart(sn.d, sn.a) && k
            < sn.r.invocations.len(),
        forall|j: int|
            0 <= j < k ==> exit_holds(
                sn.sem.codecs,
                sn.d,
                #[trigger] sn.r.invocations[j],
                carried_words(sn, ws),
            ),
    ensures
        entry_holds(sn.sem.codecs, sn.d, sn.r.invocations[k as int], carried_words(sn, ws)),
{
    let (cx, env, ki, st) = (
        sn.sem.codecs,
        carried_words(sn, ws),
        k as int,
        sn.r.invocations[k as int],
    );
    assert forall|j: int, y: int|
        0 <= j < ki && 0 <= y < exit_of(sn.d, sn.r, j).len() implies #[trigger] holds(
        cx,
        invocation_exit(sn.r.invocations[j]),
        sn.r.invocations[j].args,
        sn.r.invocations[j].names,
        exit_of(sn.d, sn.r, j)[y],
        env,
    ) by {
        assert(exit_holds(cx, sn.d, sn.r.invocations[j], env));
        assert(exit_of(sn.d, sn.r, j) == sn.d.plans[sn.r.invocations[j].plan as int].exit);
    }
    assert forall|x: int| 0 <= x < sn.d.plans[st.plan as int].entry.len() implies holds(
        cx,
        invocation_entry(st),
        st.args,
        st.names,
        #[trigger] sn.d.plans[st.plan as int].entry[x],
        env,
    ) by {
        assert(entry_of(sn.d, sn.r, ki) == sn.d.plans[st.plan as int].entry);
        lemma_pre_sourced(pe, sn.sem, sn.d, sn.r, ki, x);
        let f = entry_of(sn.d, sn.r, ki)[x];
        if is_ingress_assert(sn.d, f) && arrives(sn.d, sn.r, ki, f) {
            lemma_pre_ingress(pe, sn.sem, sn.d, sn.r, ki, x);
            lemma_pre_leaves_named(pe, sn.sem, sn.d, sn.r, run_marks(sn.sem, sn.d, sn.r));
            assert(!is_source(sn.a, f->Stores_target.node)) by {
                reveal(sources_apart);
            }
            lemma_says_nothing(
                sn,
                ws,
                invocation_entry(st),
                st.args,
                st.names,
                (f->Stores_view, f->Stores_target),
                (run_marks(sn.sem, sn.d, sn.r), leaf_env(sn.d, sn.r)),
            );
        } else if ki == 0 && !(f is Stores) {
            lemma_pre_startup(pe, sn.sem, sn.d, sn.r, x);
            lemma_holds_int(
                no_codecs(),
                cx,
                invocation_entry(st),
                st.args,
                IMap::empty(),
                st.names,
                f,
                IMap::empty(),
                env,
            );
        } else {
            crate::execution::run::emissions_explained::points::lemma_entry_carried(
                sn.d,
                sn.r,
                ki,
                x,
            );
            if !(exists|j: int, y: int|
                0 <= j < ki && 0 <= y < exit_of(sn.d, sn.r, j).len() && #[trigger] carried(
                    sn.d,
                    sn.r,
                    j,
                    y,
                    ki,
                    x,
                )) {
                lemma_pre_points(pe, sn.sem, sn.d, sn.r, ki, x, env);
            } else {
                let (j, y) = choose|j: int, y: int|
                    0 <= j < ki && 0 <= y < exit_of(sn.d, sn.r, j).len() && #[trigger] carried(
                        sn.d,
                        sn.r,
                        j,
                        y,
                        ki,
                        x,
                    );
                lemma_pre_carry(pe, sn.sem, sn.d, sn.r, j, y, ki, x, env);
            }
        }
    }
}

/// Invocation `k` leaves the words that are carried, if each invocation before it left them.
proof fn lemma_exit_carries(pe: SemanticsEnv, sn: ReadRun, ws: IMap<ValueId, Tensor>, k: nat)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_left(sn.sem.codecs, sn.d, sn.r, sn.a)
            && words_left(sn, ws) && sources_apart(sn.d, sn.a),
        k < sn.r.invocations.len(),
        forall|j: int|
            0 <= j < k ==> exit_holds(
                sn.sem.codecs,
                sn.d,
                #[trigger] sn.r.invocations[j],
                carried_words(sn, ws),
            ),
    ensures
        exit_holds(sn.sem.codecs, sn.d, sn.r.invocations[k as int], carried_words(sn, ws)),
{
    // The invocations' facts are handed on as they are: open, each call would prove them anew.
    hide(exit_holds);
    lemma_entry_carries(pe, sn, ws, k);
    lemma_invocation_known(pe, sn.sem, sn.d, sn.r, k);
    lemma_invocation_carries(pe, sn, ws, k as int, sn.r.invocations[k as int].units.len());
}

/// Every invocation leaves the words that are carried.
proof fn lemma_exits_carry(pe: SemanticsEnv, sn: ReadRun, ws: IMap<ValueId, Tensor>, k: nat)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_left(sn.sem.codecs, sn.d, sn.r, sn.a)
            && words_left(sn, ws) && sources_apart(sn.d, sn.a),
        k <= sn.r.invocations.len(),
    ensures
        forall|j: int|
            0 <= j < k ==> exit_holds(
                sn.sem.codecs,
                sn.d,
                #[trigger] sn.r.invocations[j],
                carried_words(sn, ws),
            ),
    decreases k,
{
    hide(exit_holds);
    if k > 0 {
        let m = (k - 1) as nat;
        lemma_exits_carry(pe, sn, ws, m);
        lemma_exit_carries(pe, sn, ws, m);
    }
}

// ---------------------------------------------------------------- The host's read
/// **A word that the host has read is the word that its unit left.**
proof fn lemma_read_is_left(pe: SemanticsEnv, sn: ReadRun, ws: IMap<ValueId, Tensor>, i: int)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && sources_left(sn.sem.codecs, sn.d, sn.r, sn.a)
            && words_left(sn, ws) && sources_apart(sn.d, sn.a),
        reads_backed(sn.sem, sn.d, sn.r, sn.rd) && 0 <= i < sn.rd.len() && is_source(
            sn.a,
            sn.rd[i].value.node,
        ),
    ensures
        carried_words(sn, ws).contains_key(sn.rd[i].value) && carried_words(sn, ws)[sn.rd[i].value]
            == Outcome::Ok(sn.rd[i].out),
{
    let (cx, e, env) = (sn.sem.codecs, sn.rd[i], carried_words(sn, ws));
    let k = e.invocation as int;
    let (id, st) = (e.value, sn.r.invocations[k]);
    assert(emission_backed(cx, sn.d, sn.r, e)) by {
        reveal(reads_backed);
    }
    lemma_exits_carry(pe, sn, ws, (k + 1) as nat);
    lemma_serve_invariant_after_invocations(pe, sn.sem, sn.d, sn.r, (k + 1) as nat);
    lemma_serve_invariant_after_invocations(pe, sn.sem, sn.d, sn.r, k as nat);
    let (env0, env1) = (
        run_env(sn.sem, sn.d, sn.r, k as nat),
        run_env(sn.sem, sn.d, sn.r, (k + 1) as nat),
    );
    let f = exit_of(sn.d, sn.r, k)[e.via as int];
    let (v, t) = (f->Stores_view, f->Stores_target);
    assert(f == MemAssert::Stores { view: v, target: t });
    lemma_inv_exit(sn.sem, sn.d, sn.r, (k + 1) as nat, k, e.via as int);
    assert(holds(cx, invocation_exit(st), st.args, st.names, f, env)) by {
        assert(exit_holds(cx, sn.d, sn.r.invocations[k], env));
        assert(exit_of(sn.d, sn.r, k) == sn.d.plans[st.plan as int].exit);
    }
    assert(element_backed(cx, st, v, t, e, 0));
    let p0 = element_point(cx, st, v, t, e, 0);
    assert(stores_at(cx, invocation_exit(st), st.args, st.names, v, t, env1, p0));
    // So a unit of the invocation computed it: the run's valuation has it now, and had it not
    // before.
    assert(env1.contains_key(id));
    assert(!env0.contains_key(id) && !leaf_env(sn.d, sn.r).contains_key(id)) by {
        assert(in_invocation(sn.r, k, id.step));
        lemma_pre_not_pad(pe, sn.sem, sn.d, sn.r, k, id.step);
        reveal(sources_apart);
        if env0.contains_key(id) {
            lemma_inv_dom(sn.sem, sn.d, sn.r, k as nat, id);
            let j = choose|j: int| 0 <= j < k && #[trigger] in_invocation(sn.r, j, id.step);
            lemma_pre_unique(pe, sn.sem, sn.d, sn.r, j, k, id.step);
        }
    }
    lemma_run_env_succ(sn.sem, sn.d, sn.r, k as nat);
    lemma_fold_env_dom(
        evaluation_context_of(sn.sem, sn.d, sn.r),
        sn.d,
        st,
        env0,
        st.units.len(),
        id,
    );
    let u = choose|u: int|
        0 <= u < st.units.len() && #[trigger] defines(
            contract_of(sn.d, st.plan, u),
            plan_unit(sn.d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        );
    assert(computed_by(sn.d, sn.r, id, k, u)) by {
        reveal(computed_by);
    }
    lemma_buffer_untouched(pe, sn, ws, id, k, u);
    let word = ws[id];
    assert(word.len() == e.out.len()) by {
        reveal(left_word);
    }
    assert forall|el: int| 0 <= el < e.out.len() implies word[el] == e.out[el] by {
        assert(element_backed(cx, st, v, t, e, el));
        let pt = element_point(cx, st, v, t, e, el);
        assert(stores_at(cx, invocation_exit(st), st.args, st.names, v, t, env, pt));
    }
    assert(word =~= e.out);
}

/// The place where element `el` of an emission was read.
proof fn element_point(
    cx: CodecEnv,
    st: PlanInvocation,
    v: View,
    t: TargetName,
    e: Emission,
    el: int,
) -> (pt: Point)
    requires
        element_backed(cx, st, v, t, e, el),
    ensures
        point_ok(invocation_exit(st), st.args, v, pt) && target_id(
            invocation_exit(st),
            st.args,
            st.names,
            t,
            pt,
        ) == Some((e.value, el)) && view_scalar(cx, invocation_exit(st), st.args, v, pt) == Some(
            Scalar::Finite(e.out[el]),
        ),
{
    reveal(element_backed);
    choose|pt: Point| #[trigger]
        point_ok(invocation_exit(st), st.args, v, pt) && target_id(
            invocation_exit(st),
            st.args,
            st.names,
            t,
            pt,
        ) == Some((e.value, el)) && view_scalar(cx, invocation_exit(st), st.args, v, pt) == Some(
            Scalar::Finite(e.out[el]),
        )
}

/// Where the words that are carried stand, the read words stand.
proof fn lemma_read_there(
    sn: ReadRun,
    ws: IMap<ValueId, Tensor>,
    m: Mem,
    args: Args,
    names: Names,
    p: Port,
    t: TargetName,
)
    requires
        port_stored(sn.sem.codecs, m, args, names, p, t, carried_words(sn, ws)) && is_source(
            sn.a,
            t.node,
        ),
        forall|i: int|
            0 <= i < sn.rd.len() && is_source(sn.a, (#[trigger] sn.rd[i]).value.node)
                ==> carried_words(sn, ws).contains_key(sn.rd[i].value) && carried_words(
                sn,
                ws,
            )[sn.rd[i].value] == Outcome::Ok(sn.rd[i].out),
    ensures
        port_stored(sn.sem.codecs, m, args, names, p, t, read_words(sn.rd, sn.a)),
{
    let (cx, e1, e2) = (sn.sem.codecs, carried_words(sn, ws), read_words(sn.rd, sn.a));
    assert forall|pt: Point| #[trigger]
        stores_at(cx, m, args, names, p.view, t, e1, pt) implies stores_at(
        cx,
        m,
        args,
        names,
        p.view,
        t,
        e2,
        pt,
    ) by {
        let (id, e) = target_id(m, args, names, t, pt)->0;
        if word_out(sn.rd, sn.a, id) is Some {
            let i = lemma_word_out(sn.rd, sn.a, id);
            assert(sn.rd[i].value == id);
        }
    }
    if p.zero.len() == 0 {
        let s = MemAssert::Stores { view: p.view, target: t };
        assert(holds(cx, m, args, names, s, e1));
        assert(holds(cx, m, args, names, s, e2));
    }
}

/// **`joins_took_words`**, of any run that serving's premises hold of, whose fed outputs are left
/// as one word each (`sources_left`) and copied by units that compute nothing (`sources_apart`),
/// and whose reads are the host's (`reads_backed`).
pub proof fn theorem_joins_took(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
)
    requires
        serve_premises(pe, sem, d, r),
        sources_left(sem.codecs, d, r, a) && sources_apart(d, a),
        reads_backed(sem, d, r, rd),
    ensures
        joins_took_words(sem, d, r, a, rd),
{
    let sn = ReadRun { sem, d, r, a, rd };
    let ws = lemma_words_left(sn);
    reveal(joins_took_words);
    let env = carried_words(sn, ws);
    assert forall|i: int|
        0 <= i < rd.len() && is_source(a, (#[trigger] rd[i]).value.node) implies env.contains_key(
        rd[i].value,
    ) && env[rd[i].value] == Outcome::Ok(rd[i].out) by {
        lemma_read_is_left(pe, sn, ws, i);
    }
    assert forall|k: int, u: int, p: int|
        #![trigger plan_unit(d, r.invocations[k].plan, u).binding.inputs[p]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= p
            < contract_of(d, r.invocations[k].plan, u).inputs.len() && has_join(
            plan_unit(d, r.invocations[k].plan, u).binding,
            a,
        ) && is_source(
            a,
            plan_unit(d, r.invocations[k].plan, u).binding.inputs[p].node,
        ) implies port_stored(
        sem.codecs,
        entry(r.invocations[k].units[u]),
        r.invocations[k].units[u].args,
        r.invocations[k].names,
        contract_of(d, r.invocations[k].plan, u).inputs[p],
        plan_unit(d, r.invocations[k].plan, u).binding.inputs[p],
        read_words(rd, a),
    ) by {
        let (st, c, b) = (
            r.invocations[k],
            contract_of(d, r.invocations[k].plan, u),
            plan_unit(d, r.invocations[k].plan, u).binding,
        );
        lemma_exits_carry(pe, sn, ws, k as nat);
        lemma_entry_carries(pe, sn, ws, k as nat);
        lemma_invocation_known(pe, sem, d, r, k as nat);
        lemma_invocation_carries(pe, sn, ws, k, u as nat);
        lemma_pre_unit(pe, sem, d, r, k, u);
        lemma_read_there(
            sn,
            ws,
            entry(st.units[u]),
            st.units[u].args,
            st.names,
            c.inputs[p],
            b.inputs[p],
        );
    }
}

} // verus!
