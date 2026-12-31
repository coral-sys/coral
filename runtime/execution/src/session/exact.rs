//! **The exact-kernel corollary of `theorem_e2e`** (`corollary_exact`): under an exact policy, a
//! clean emission of a run's finished records equals the reference model's exact value at its base
//! node, on the run's own client inputs and pinned weights.
//!
//! It joins the end-to-end theorem's two halves and uses nothing else: the serving conclusion on
//! the cut run (`serve_holds` on `cut(r, k)`) and the reference conclusion
//! (`rewrites_keep_reference`). So it shows that the two halves speak of one graph, one input, one
//! weight map and one emission.
//!
//! - `exact_policy`, `full_node`, `clean` and `reference_env` are conditions of the special case,
//!   written in the implication as `theorem_e2e` writes its own; they are no premises of the claim.
//! - It speaks of clean emissions, as the serving claim does: no value the emission was computed
//!   from has a fault.
//! - It compares through the base of the emitted value: a replica's copy (sub 1 or more) is
//!   compared with the reference value of its base node. An emission from one part of a split value
//!   (not `full_node`) has no single reference value.
//! - That some reference valuation names the base value at all is the reference half's conclusion
//!   (B), `reference_names_full`, under `exact_lens_all` and `pad_slices_all`.
//! - No run is shown yet that meets these conditions together.
#[cfg(verus_keep_ghost)]
use super::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use super::premises::*;
#[cfg(verus_keep_ghost)]
use super::theorem_e2e;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::lemma_no_choice;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::run_miss::lemma_clean_taint;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;

verus! {

/// A value of the finished records that is computed from no fault and from no miss is computed from
/// neither.
proof fn lemma_clean_of_both(w: Served, k: nat, v: ValueId)
    requires
        clean(
            evaluation_context_of(w.sem, w.d, cut(w.r, k)),
            run_faults(w.sem.codecs, w.d, cut(w.r, k)),
            v,
        ),
        clean(
            evaluation_context_of(w.sem, w.d, cut(w.r, k)),
            run_misses(w.sem, w.d, cut(w.r, k)),
            v,
        ),
    ensures
        clean(
            evaluation_context_of(w.sem, w.d, cut(w.r, k)),
            run_taint(w.sem, w.d, cut(w.r, k)),
            v,
        ),
{
    lemma_clean_taint(w.sem, w.d, cut(w.r, k));
}

/// **Exact kernels: a clean emission is the reference's exact value.** For the finished records
/// `0..=k` of a run (`c = cut(r, k)`), under an exact policy, emission `j` of `c`, if computed from
/// no fault and no miss and from a full node of the rewritten graph, equals the exact reference
/// rollout of the reference graph at its base value, on `c`'s client inputs and pinned weights. The
/// proof calls `theorem_e2e` and reads two of its conclusions. The step rule `R`, the checkpoint
/// format `F` and the others name `theorem_e2e`'s instance; no conclusion this reads depends on
/// them.
pub proof fn corollary_exact<
    P: PageReusePolicy,
    O: OpList,
    R: StepRule<O>,
    F: CheckpointFormat,
    C: CodecList,
>(pe: SemanticsEnv, w: Served, k: nat, j: int, ref_env: Env)
    requires
        e2e_serving(pe, w.sem, w.d, w.r, k),
        e2e_reference(pe, w.d),
        exact_policy(pe.policy),
        0 <= j < cut(w.r, k).emitted.len(),
        clean(
            evaluation_context_of(w.sem, w.d, cut(w.r, k)),
            run_faults(w.sem.codecs, w.d, cut(w.r, k)),
            cut(w.r, k).emitted[j].value,
        ),
        clean(
            evaluation_context_of(w.sem, w.d, cut(w.r, k)),
            run_misses(w.sem, w.d, cut(w.r, k)),
            cut(w.r, k).emitted[j].value,
        ),
        full_node(w.d.cert, cut(w.r, k).emitted[j].value.node),
        reference_env(
            pe.policy,
            w.d.reference_graph,
            cut(w.r, k).step_graph,
            cut(w.r, k).ingress,
            cut(w.r, k).weights,
            ref_env,
        ),
        ref_env.contains_key(base_value(cut(w.r, k).emitted[j].value)),
    ensures
        ref_env[base_value(cut(w.r, k).emitted[j].value)] == Outcome::Ok(
            cut(w.r, k).emitted[j].out,
        ),
{
    // The step rule and the checkpoint speak only of conclusions this proof does not read.
    let (rule, ck) = (arbitrary::<R>(), arbitrary::<Checkpoint<F>>());
    theorem_e2e::<P, O, R, F, C>(pe, w, rule, ck, k);
    let c = cut(w.r, k);
    let v = c.emitted[j].value;
    lemma_clean_of_both(w, k, v);
    let p = exact_only_policy(pe.policy);
    // The serving half: one valuation of the run's world, equal to the emission where it is clean.
    reveal(serve_holds);
    let env = choose|env: Env| #[trigger]
        explains(evaluation_context_of(w.sem, w.d, c), run_taint(w.sem, w.d, c), env) && forall|
            k2: int,
        |
            #![trigger c.emitted[k2]]
            0 <= k2 < c.emitted.len() ==> {
                &&& env.contains_key(c.emitted[k2].value)
                &&& clean(
                    evaluation_context_of(w.sem, w.d, c),
                    run_taint(w.sem, w.d, c),
                    c.emitted[k2].value,
                ) ==> env[c.emitted[k2].value] == Outcome::Ok(c.emitted[k2].out)
            };
    assert(env.contains_key(v) && env[v] == Outcome::Ok(c.emitted[j].out));
    // The two halves read one world: the run's policy is the exact reading of the deployment's.
    reveal(e2e_serving);
    assert(w.sem.policy == pe.policy);
    assert(p.rel =~= pe.policy.rel);
    assert(p == pe.policy);
    let wd = optimized_graph_world(
        p,
        w.d.reference_graph,
        w.d.cert,
        c.step_graph,
        w.sem.codecs,
        c.ingress,
        c.weights,
    );
    assert(evaluation_context_of(w.sem, w.d, c) == wd);
    assert(reference_env(p, w.d.reference_graph, c.step_graph, c.ingress, c.weights, ref_env));
    // The reference half, at this valuation, this reference and this value.
    lemma_no_choice(pe.policy, w.d.reference_graph, w.d.cert);
    reveal(rewrites_keep_exact);
    assert(explains(wd, run_taint(w.sem, w.d, c), env));
    assert(clean(wd, run_taint(w.sem, w.d, c), v));
    assert(env[v] == ref_env[base_value(v)]);
}

/// The value of `v`'s base node at `v`'s step: the reference graph's name for it.
// verus-lint: allow(no-new-open-spec): the corollary's statement names it; a reader must see it
pub open spec fn base_value(v: ValueId) -> ValueId {
    ValueId { step: v.step, node: base_id(v.node) }
}

} // verus!
