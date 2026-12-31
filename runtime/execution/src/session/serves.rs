//! **From the session's state to the conclusions of the end-to-end theorem**
//! (`lemma_session_serves`). It restates no lemma of the engine: it calls the producer
//! (`lemma_runs_physical` and `lemma_runs_reachable_prefix`), the lemmas of verified startup, and
//! `theorem_e2e`.
//!
//! The run is read between records: records `0..=k` have finished, and a later one may be only
//! partly submitted. Nothing is concluded about a record after `k`. The lemma holds for any number
//! of devices and any step rule.
//!
//! **Each conclusion has its own premises**, as in `theorem_e2e`, so a false fact about one
//! property does not affect the others. The `requires` has only what the checks at verified startup
//! prove and which session is meant. Everything else is a condition of the conclusions that need
//! it:
//!
//! | Conclusion | Conditions |
//! | --- | --- |
//! | physical safety | `physical_facts` |
//! | serving | `physical_facts`, `serving_facts` |
//! | `request_dependencies_and_leaves_valid` | `physical_facts`, `rule_requests_ok` |
//! | the reference link | none |
//! | the checkpoint | `meaning_stays` |
//!
//! The remaining premises are `open_physical` and `open_serving` of the producer, and
//! `rule_requests_ok` and `claim_facts` here. Each stands in one place only. The running session
//! proves them of itself, and its own state too (`session_runs`, `meaning_stays`, `session_values`,
//! `clients_facts`), in `execution_state::needs_proof`.
#[cfg(verus_keep_ghost)]
use super::checkpoint::weights_loaded;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{Checkpoint, serves_checkpoint};
#[cfg(verus_keep_ghost)]
use super::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use super::host_built::lemma_copies_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::host_works_did;
#[cfg(verus_keep_ghost)]
use super::opened::{lemma_startup_ints, CheckedLoadPlan};
#[cfg(verus_keep_ghost)]
use super::startup_gives::{lemma_startup_checkpoint, lemma_startup_env, lemma_startup_weights};
#[cfg(verus_keep_ghost)]
use super::startup_kept::fixed_at_startup;
#[cfg(verus_keep_ghost)]
use super::pinned_ingress::{lemma_opened_weights_fixed, loaded_weights};
#[cfg(verus_keep_ghost)]
use super::premises::*;
#[cfg(verus_keep_ghost)]
use super::producer::{
    lemma_duties_met, lemma_runs_physical, lemma_runs_reachable_prefix, open_physical, open_rules,
    open_serving, plans_accepted, ran_physical,
};
#[cfg(verus_keep_ghost)]
use super::session_run::{
    lemma_meaning_stays, lemma_session_runs, meaning_stays, session_runs, session_values,
    SessionParts,
};
#[cfg(verus_keep_ghost)]
use super::sources_unread::{inputs_unread, lemma_inputs_unread};
#[cfg(verus_keep_ghost)]
use super::theorem_e2e;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::declared::all_declared;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::kept_placed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{buffer_writers_ordered, joints_ordered};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::kept_stated;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::model_matches;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lens_ok, readout_facts, verified, VerifiedDeployment};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    ReqId, ReqInput, RequestMap, Served, request_dependencies_and_leaves_valid,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    rule_place, rule_request, rule_requests_ok, table_admitted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_cut_serving;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::parts_ordered;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::{facts_in_line, walk_ctx};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **What an accepted deployment and its checked step rule give**, for any run: the plan verifier's
/// facts, that every unit runs a kernel that the target root declares, and the check of the rule.
/// All of it is proved: `Session::startup_facts` ensures it for the session's own deployment and
/// rule.
#[verifier::opaque]
pub closed spec fn accepted<'a, L: SessionLibrary, R: StepRule<L::Ops>>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
) -> bool {
    &&& v.raw().den() == v.d()
    &&& verified(v.d(), v.pe())
    &&& readout_facts(v.raw())
    &&& copies_ok(v.raw())
    &&& entry_facts_at_exits(v.d()) && entry_params_fixed(v.d()) && kept_stated(v.raw())
        && kept_placed(v.raw())
    &&& buffer_writers_ordered(v.d()) && joints_ordered(v.d())
    &&& model_matches(v.model(), v.raw())
    &&& all_declared::<L>(v.raw())
    &&& v.pe().codecs == codecs_of::<L::Codecs>(v.raw().policy.codecs@)
    &&& rule_checked::<L::Ops, R>(v.d(), v.pe(), rule)
}

/// `accepted`, from its parts.
pub(super) proof fn lemma_accepted<'a, L: SessionLibrary, R: StepRule<L::Ops>>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
)
    requires
        v.raw().den() == v.d(),
        verified(v.d(), v.pe()),
        readout_facts(v.raw()),
        copies_ok(v.raw()),
        entry_facts_at_exits(v.d()) && entry_params_fixed(v.d()) && kept_stated(v.raw())
            && kept_placed(v.raw()),
        buffer_writers_ordered(v.d()) && joints_ordered(v.d()),
        model_matches(v.model(), v.raw()),
        all_declared::<L>(v.raw()),
        v.pe().codecs == codecs_of::<L::Codecs>(v.raw().policy.codecs@),
        rule_checked::<L::Ops, R>(v.d(), v.pe(), rule),
    ensures
        accepted::<L, R>(v, rule),
{
    reveal(accepted);
}

/// **`accepted` is the conjunction of its parts**, for a proof in another crate.
pub proof fn lemma_accepted_lines<'a, L: SessionLibrary, R: StepRule<L::Ops>>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
)
    ensures
        accepted::<L, R>(v, rule) == {
            &&& v.raw().den() == v.d()
            &&& verified(v.d(), v.pe())
            &&& readout_facts(v.raw())
            &&& copies_ok(v.raw())
            &&& entry_facts_at_exits(v.d()) && entry_params_fixed(v.d()) && kept_stated(v.raw())
                && kept_placed(v.raw())
            &&& buffer_writers_ordered(v.d()) && joints_ordered(v.d())
            &&& model_matches(v.model(), v.raw())
            &&& all_declared::<L>(v.raw())
            &&& v.pe().codecs == codecs_of::<L::Codecs>(v.raw().policy.codecs@)
            &&& rule_checked::<L::Ops, R>(v.d(), v.pe(), rule)
        },
{
    reveal(accepted);
}

/// What `accepted` says of the plans, in the form that the lemmas of the parts take.
pub(super) proof fn lemma_accepted_plans<'a, L: SessionLibrary, R: StepRule<L::Ops>>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
)
    requires
        accepted::<L, R>(v, rule),
    ensures
        verified(v.d(), v.pe()),
        readout_facts(v.raw()),
        plans_accepted(v.raw(), v.pe()),
{
    reveal(accepted);
    lemma_copies_checked(v.raw());
    reveal(plans_accepted);
}

/// **Which session is meant**: the one opened with this startup, plan data and step rule. It ties
/// the parts of `h` that startup fixed to what was opened, and says nothing of the run.
#[verifier::opaque]
pub open spec fn opened_with<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
) -> bool {
    &&& h.fixed_at_startup == fixed_at_startup(startup.0, v.pe(), h.sides.devices())
    &&& h.opened.1.raw == v.raw()
    &&& h.loaded_weights == loaded_weights(startup.0, startup.2.files)
    &&& h.links == R::links(rule.words())
}

/// **What physical safety takes** besides verified startup: what the session submitted is what the
/// run ran, the trusted premises about what the devices and the host did, and what the session
/// proves of itself. None of it is about a value.
#[verifier::opaque]
pub open spec fn physical_facts<'a, L: SessionLibrary, B: Backend, K: HostKernel<B>>(
    v: VerifiedDeployment<'a, L>,
    h: SessionParts<'a, B, K>,
    w: Served,
    k: nat,
) -> bool {
    // The session.
    &&& session_runs(
        h,
        v.pe(),
        w.d,
        w.r,
    )
    // What the devices and the host did: trusted.
    &&& ran_physical(h, w.d, w.r)
    // What the session proves of itself.
    &&& open_physical(h, w.d, w.r, k)
}

/// **What serving takes** besides `physical_facts`: the claim is read with the session's meaning,
/// the run's values are the ones that the session knows, the trusted premise about what kernels
/// compute, and what the session proves about values.
#[verifier::opaque]
pub open spec fn serving_facts<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    w: Served,
    k: nat,
) -> bool {
    // The session.
    &&& h.fixed_at_startup.sem
        == w.sem
    // The session: the values that its run took in, that its host units computed and that it
    // emitted.
    &&& session_values(
        h,
        w.r,
    )
    // Kernel calls kept to their bytes and copied exactly: a trusted premise. It does not say that
    // every value is right (`run_misses`).
    &&& device_ok(
        w.sem,
        w.d,
        w.r,
    )
    // What the session proves about values.
    &&& open_serving(h, w.d, w.r, k)
}

/// **What the session knows of its deliveries**: each step belongs to its own request, the rule's
/// history condition holds, and each delivery came from a finished record. `w` is the stitched run,
/// in which a preempted request has one chain. Where no request was preempted it is the run itself.
#[verifier::opaque]
pub open spec fn claim_facts<O: OpList, R: StepRule<O>>(
    w: Served,
    h: Deliveries<R::ReqState>,
    rule: R,
    k: nat,
) -> bool {
    &&& steps_owned(w.m, h)
    &&& rule.log_ok(w, h)
    &&& delivered_upto(w, h, k)
}

/// **What ties the request table to the clients**: the emitter keeps its record of what it
/// admitted, and the table `m` records only those requests, each with the input and the seed that
/// admission fixed. `Delivery::inv` gives both for the session's own table.
#[verifier::opaque]
pub open spec fn clients_facts<O: OpList, R: StepRule<O>, W>(
    emit: &Emitter<R::ReqState, W>,
    rule: R,
    m: RequestMap,
) -> bool {
    // The session.
    &&& emit.inv::<O, R>(
        &rule,
    )
    // The session. The table names requests that the emitter admitted.
    &&& emit.invocations_only_admitted(m)
}

/// What the checks of verified startup prove of the plans and of record 0, in the form that the
/// producer takes.
pub proof fn lemma_opened_for<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    r: Run,
)
    requires
        accepted::<L, R>(v, rule),
        startup.0.checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            startup.1,
            startup.2.files,
            startup.2.pins,
        ),
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
        session_runs(h, v.pe(), v.d(), r),
    ensures
        plans_accepted(h.opened.1.raw, v.pe()),
        super::opened::first_entry_stored(v.d(), r),
{
    let (o, load, ck) = startup;
    lemma_accepted_plans::<L, R>(v, rule);
    reveal(accepted);
    reveal(opened_with);
    lemma_session_runs(h, v.pe(), v.d(), r);
    lemma_startup_ints::<F, L::Codecs>(o, v.model(), v.raw(), load, ck.files, ck.pins, r);
}

/// **The conditions of the trusted premises about what ran hold for the session's run**
/// (`producer::lemma_duties_met`), given its startup. The session proves its fact about pages
/// (`pages_waited`) from them, so this lemma does not read that fact.
pub proof fn lemma_opened_duties<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    r: Run,
    k: nat,
)
    requires
        accepted::<L, R>(v, rule),
        startup.0.checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            startup.1,
            startup.2.files,
            startup.2.pins,
        ),
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
        k < r.invocations.len(),
        session_runs(h, v.pe(), v.d(), r) && open_rules(h, v.d(), r) && ran_physical(h, v.d(), r),
    ensures
        engine_duties(v.d(), r) && walk_ctx(v.d(), r) && facts_in_line(v.d(), r) && parts_ordered(
            v.d(),
            r,
        ),
{
    lemma_opened_for::<L, R, B, K, F>(v, rule, h, startup, r);
    lemma_duties_met(h, v.pe(), v.d(), r, k);
}

/// The premises of physical safety and of `request_dependencies_and_leaves_valid`, from the
/// producer's physical lemma. The session's theorem calls it too, for what holds of a run before
/// anything is known of its values.
pub proof fn lemma_physical_sets<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    w: Served,
    k: nat,
)
    requires
        accepted::<L, R>(v, rule),
        w.d == v.d(),
        startup.0.checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            startup.1,
            startup.2.files,
            startup.2.pins,
        ),
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
        k < w.r.invocations.len(),
        physical_facts(v, h, w, k),
    ensures
        e2e_physical(w.d, w.r, k),
        // What the lemmas about values need to know of the ops and of the host's own work.
        host_works_did(w.d, w.r, h.sides.ran()),
        // No op reads a byte that the host was given for a later record, so an entry fact about
        // such a byte says what arrived.
        inputs_unread(w.d, w.r, h.sides.ran()),
        rule_requests_ok(cut_served(w, k), rule) ==> e2e_request_dependencies::<L::Ops, R>(
            v.pe(),
            w,
            rule,
            k,
        ),
{
    reveal(physical_facts);
    lemma_opened_for::<L, R, B, K, F>(v, rule, h, startup, w.r);
    lemma_runs_physical(h, v.pe(), w.d, w.r, k);
    lemma_inputs_unread(h, v.pe(), w.d, w.r, k);
    reveal(accepted);
    reveal(e2e_physical);
    reveal(e2e_request_dependencies);
}

/// The premises of serving, from the producer's serving lemma.
pub proof fn lemma_serving_sets<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    w: Served,
    k: nat,
)
    requires
        accepted::<L, R>(v, rule),
        w.d == v.d(),
        startup.2.model == v.model(),
        startup.0.checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            startup.1,
            startup.2.files,
            startup.2.pins,
        ),
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
        k < w.r.invocations.len(),
        physical_facts(v, h, w, k),
        serving_facts(h, w, k),
    ensures
        e2e_serving(v.pe(), w.sem, w.d, w.r, k),
{
    reveal(physical_facts);
    reveal(serving_facts);
    lemma_opened_for::<L, R, B, K, F>(v, rule, h, startup, w.r);
    lemma_startup_env(v.pe());
    reveal(accepted);
    reveal(opened_with);
    lemma_opened_weights_fixed::<F, L::Codecs>(startup.0, v.raw(), startup.1, startup.2);
    assert(links_ok(optimized_graph(w.d), h.links)) by {
        reveal(rule_checked);
    }
    lemma_runs_reachable_prefix(h, v.pe(), w.d, w.r, k);
    reveal(e2e_serving);
}

/// **The run up to record `k` is reachable**, from the session's facts and the trusted premise
/// about kernels. The core's serving theorem starts from this.
pub proof fn lemma_session_reachable<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    w: Served,
    k: nat,
)
    requires
        accepted::<L, R>(v, rule),
        w.d == v.d(),
        startup.2.model == v.model(),
        startup.0.checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            startup.1,
            startup.2.files,
            startup.2.pins,
        ),
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
        k < w.r.invocations.len(),
        physical_facts(v, h, w, k),
        serving_facts(h, w, k),
    ensures
        reachable(w.sem, w.d, cut(w.r, k)),
{
    lemma_serving_sets::<L, R, B, K, F>(v, rule, h, startup, w, k);
    reveal(e2e_serving);
    lemma_cut_serving(w.sem, w.d, w.r, k);
}

/// The request table of the run cut after a finished record `k` also holds what the clients
/// submitted: a cut changes no input and no seed.
pub proof fn lemma_table_cut<O: OpList, R: StepRule<O>>(
    w: Served,
    rule: R,
    k: nat,
    submitted: Map<ReqId, ReqInput>,
)
    requires
        table_admitted(w.m, submitted, rule),
    ensures
        table_admitted(cut_served(w, k).m, submitted, rule),
{
    let c = cut_served(w, k);
    lemma_map_upto(w.m, c.r.step_graph.steps.len());
    reveal(table_admitted);
    assert forall|q: ReqId| #[trigger] c.m.contains_key(q) implies submitted.contains_key(q)
        && c.m[q].input == submitted[q] && rule.admits_ok(c.m[q].input) && (rule.client_seed(
        c.m[q].input,
    ) matches Some(x) ==> c.m[q].resolved_seed == x) by {
        assert(w.m.contains_key(q));
    }
}

/// Control: a table whose entry for request `q` has another request's input does not hold what the
/// clients submitted.
proof fn lemma_refuses_other_settings<O: OpList, R: StepRule<O>>(
    m: RequestMap,
    submitted: Map<ReqId, ReqInput>,
    rule: R,
    q: ReqId,
    p: ReqId,
)
    requires
        m.contains_key(q),
        m[q].input == submitted[p],
        submitted[p] != submitted[q],
    ensures
        !table_admitted(m, submitted, rule),
{
    reveal(table_admitted);
}

/// **The session serves what the end-to-end theorem says**, for its finished records `0..=k`, each
/// conclusion under its own conditions.
///
/// `h` is the session's state. `startup` is what startup found: the checked load plan and weights,
/// the number of the load plan, and the checkpoint. `w` is the run as served: the semantics, the
/// deployment, the run with the world in it, and the request table.
///
/// It holds for every world for which the trusted premises about what ran hold. That the real run
/// has inner values for the units that its devices ran, which nobody observes, is part of the
/// premise `device_ok`. For the units that the host ran, `host_values_named` defines them. This
/// lemma does not say that `w.r` is the session's run with that world in it
/// (`unseen_run_parts::run_with_unseen_parts`).
pub proof fn lemma_session_serves<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    w: Served,
    k: nat,
)
    requires
// What the checks at verified startup give, all proved, and a record that exists.

        accepted::<L, R>(v, rule),
        w.d == v.d(),
        startup.2.model == v.model(),
        startup.0.checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            startup.1,
            startup.2.files,
            startup.2.pins,
        ),
        k < w.r.invocations.len(),
        // The session is the one opened with this startup. This says nothing of the run.
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
    ensures
// Physical safety.

        physical_facts(v, h, w, k) ==> physical_safety_holds(w.d, cut(w.r, k)),
        // Serving.
        physical_facts(v, h, w, k) && serving_facts(h, w, k) ==> serve_holds(
            w.sem,
            w.d,
            cut(w.r, k),
        ),
        // `request_dependencies_and_leaves_valid`.
        physical_facts(v, h, w, k) && rule_requests_ok(cut_served(w, k), rule)
            ==> request_dependencies_and_leaves_valid(
            cut_served(w, k),
            R::links(rule.words()),
            rule_place::<L::Ops, R>(rule),
            rule_request::<L::Ops, R>(rule),
        ),
        // The reference link, which needs no fact of a run.
        rewrites_keep_reference(v.pe().policy, w.d.reference_graph, w.d.cert),
        reference_names_full(v.pe().policy, w.d.reference_graph, w.d.cert),
        // The checkpoint: the weights of the run are the opened ones.
        meaning_stays(h, v.pe(), w.r) ==> serves_checkpoint::<F, L::Codecs>(
            w.d,
            w.r.weights,
            startup.2,
        ),
{
    let (o, load, ck) = startup;
    if physical_facts(v, h, w, k) {
        lemma_physical_sets::<L, R, B, K, F>(v, rule, h, startup, w, k);
        if serving_facts(h, w, k) {
            lemma_serving_sets::<L, R, B, K, F>(v, rule, h, startup, w, k);
        }
    }
    if meaning_stays(h, v.pe(), w.r) {
        lemma_meaning_stays(h, v.pe(), w.r);
        reveal(opened_with);
        assert(weights_loaded::<F, L::Codecs>(w.d, w.r, ck)) by {
            reveal(accepted);
            lemma_startup_checkpoint::<F, L::Codecs>(o, v.model(), v.raw(), load, ck);
            lemma_startup_weights::<F, L::Codecs>(o, v.model(), v.raw(), load, ck, w.r);
            reveal(weights_loaded);
        }
    }
    assert(e2e_reference(v.pe(), w.d) && exact_lens_all(v.pe().policy, w.d.reference_graph)
        && pad_slices_all(v.pe().policy, w.d.reference_graph, w.d.cert)) by {
        reveal(accepted);
        reveal(lens_ok);
        reveal(exact_lens_all);
        reveal(pad_slices_all);
    }
    theorem_e2e::<P, L::Ops, R, F, L::Codecs>(v.pe(), w, rule, ck, k);
}

/// Control: a run whose values are not the session's (the input rows, what a host unit computed, or
/// an output) and whose weights are not the opened ones is still physically safe, from
/// `physical_facts` alone.
proof fn lemma_safe_with_other_values<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    w: Served,
    k: nat,
)
    requires
        accepted::<L, R>(v, rule),
        w.d == v.d(),
        startup.2.model == v.model(),
        startup.0.checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            startup.1,
            startup.2.files,
            startup.2.pins,
        ),
        k < w.r.invocations.len(),
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
        physical_facts(v, h, w, k),
        !session_values(h, w.r),
        !meaning_stays(h, v.pe(), w.r),
    ensures
        physical_safety_holds(w.d, cut(w.r, k)),
{
    lemma_session_serves::<P, L, R, B, K, F>(v, rule, h, startup, w, k);
}

} // verus!
