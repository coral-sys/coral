//! The session: one engine that serves one sealed deployment, and the end-to-end theorem about what
//! it served.
//!
//! `theorem_e2e` composes the layers. The frontend hands the engine requests
//! (`coral_runtime_plugin::plugin`). The plan verifier seals the deployment (`seal_data`,
//! `seal_physical`). The engine serves a run (`reachable` and the physical premises, which the
//! running session proves of its runs: `execution_state`). The core theorems hold of any such run
//! (`premises`). The policy is not a premise: the session checks everything that it proposes. What
//! a client was given is no conclusion here: the release claim says it, of the session's own trace
//! (`coral_spec::{claim, execution::session, serving::session}`). What stays trusted is a named
//! predicate with an entry in `core/spec/premises/`. Nothing is assumed or admitted.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::model_matches;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
use coral_spec::model::value::RuleIx;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_verifier::verify::VerifiedDeployment;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_plan_rule_facts, lens_ok, name_facts, verified};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{serves_checkpoint, Checkpoint};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::{
    kept::lemma_pads_alone, lemma_request_dependencies_and_leaves_valid,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Served, request_dependencies_and_leaves_valid};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    lemma_map_upto_whole, rule_place, rule_request, rule_requests_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{cut, unfinished_serving};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{
    lemma_cut_physical, lemma_cut_serving, lemma_cut_whole, lemma_reachable_unfinished,
    lemma_unfinished,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::serve_holds::lemma_serve_holds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

pub mod opened_rule;
pub mod startup;
pub use opened_rule::RuleRefusal;
#[cfg(verus_keep_ghost)]
use opened_rule::lemma_opened_rule_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_of_row;
use opened_rule::open_rule;

pub mod backed;
pub mod concurrent_copies;
pub mod block_stays;
pub mod cache_kept;
pub mod cache_slots;
pub mod stores_there;
pub mod cut_requests;
pub mod tokens_read;
pub mod tokens_stay;
pub mod read_requests;
pub mod fed_ingress;
pub mod leaf_runs;
pub mod leaves_given;
pub mod request_table;
pub mod steps_took;
pub mod checkpoint;
pub mod covers;
pub mod cut_claim;
pub mod delivered;
pub mod records_seen;
pub mod exact;
pub mod input_ingress;
pub mod neighbour_args;
pub mod row_lines;
pub mod control;
pub use control::PageReusePolicy;
pub mod values_in_memory;
pub mod weights_sourced;
pub mod args_given;
pub mod homes;
pub mod host_built;
pub mod log_read;
pub mod kept_args;
pub mod made_homes;
pub mod host_physical;
pub mod host_read;
pub mod session_run;
pub mod staged_writes;
pub mod unseen_run_parts;
pub mod host_rows;
pub mod host_sources;
pub mod host_meets;
pub mod host_writes;
pub mod inbox_log;
pub mod inbox_names;
pub mod opened;
pub mod opened_ok;
pub mod pool_rows;
pub mod step_pages;
pub mod paged_store;
pub mod page_restore;
pub mod sources;
mod kept_entry;
pub mod last_picks;
pub mod restore_uploads;
pub mod restored_value_source;
pub mod kept_join;
pub mod values_join;
pub mod values_source;
pub mod kept_plans;
pub mod kept_outputs_run;
mod kept_sourced;
pub mod copied_values_sourced;
pub mod others_join;
pub mod buffer_part_sources;
pub mod opened_plans;
pub mod startup_gives;
pub mod startup_kept;
pub mod startup_rows;
pub mod path;
pub mod premises;
pub mod leaves_fit;
pub mod names;
pub mod staging_order_facts;
pub mod session_record_facts;
pub mod host_work_facts;
pub mod log_order_facts;
pub mod pinned_ingress;
pub mod producer;
pub mod readouts;
pub mod rules;
pub mod serves;
pub mod sources_unread;
pub mod upload_checks;
pub mod slot_order;
pub mod upload_fit;
pub mod step_records;
pub mod table_sent;
#[cfg(verus_keep_ghost)]
pub use checkpoint::*;
#[cfg(verus_keep_ghost)]
pub use premises::*;

verus! {

/// A deployment that the plan verifier accepted, with its step rule and its policy, from which a
/// running session is opened. It takes no requests itself: they reach a running session through its
/// intake (`control::intake`).
pub struct Session<'a, P: PageReusePolicy, L: SessionLibrary, R: StepRule<L::Ops>> {
    deployment: VerifiedDeployment<'a, L>,
    policy: P,
    rule: R,
    /// The row of the deployment's decode table that describes the rule.
    rule_index: RuleIx,
}

impl<'a, P: PageReusePolicy, L: SessionLibrary, R: StepRule<L::Ops>> Session<'a, P, L, R> {
    /// The step rule is the one its row describes, and was checked against the deployment
    /// (`rule_checked`).
    #[verifier::type_invariant]
    pub closed spec fn inv(&self) -> bool {
        &&& rule_of_row::<L::Ops, R>(self.deployment.raw(), self.rule, self.rule_index)
        &&& rule_checked::<L::Ops, R>(self.deployment.d(), self.deployment.pe(), self.rule)
    }

    /// Opens a session over an accepted deployment with a fresh policy. Its step rule is the first
    /// row of the deployment's decode table that names `R`. A deployment without such a row is
    /// refused, and so is one whose row has words that the rule refuses. The session has no steps
    /// until the engine's handle is opened.
    pub fn open<I>(deployment: VerifiedDeployment<'a, L>, config: P::Config) -> (s: Result<
        Self,
        RuleRefusal,
    >) where L::Decodes: DecodeAt<L::Ops, R, I>
        ensures
            s matches Ok(x) ==> x.served() == deployment,
    {
        let (rule, row) = open_rule::<L, R, I>(deployment.data())?;
        deployment.sealed_facts();
        deployment.rule_facts();
        proof {
            lemma_plan_rule_facts::<L>(deployment.raw(), deployment.keys());
            lemma_opened_rule_checked::<L, R, I>(
                deployment.d(),
                deployment.pe(),
                deployment.raw(),
                rule,
                row,
            );
        }
        Ok(Session { deployment, policy: P::fresh(config), rule, rule_index: row })
    }

    /// Brings the facts of verified startup into the caller's proof, with no runtime effect. The
    /// plan verifier accepted the deployment and checked this step rule against it. Together with a
    /// run's own facts, these meet the premises of `theorem_e2e` (`lemma_e2e_joined`). For naming a
    /// record's values: every key of the plans has a known form, and every table that a name reads
    /// is written by at most one event (`name_facts`). The deployment's graph is the model's, whose
    /// weight rows fit it (`model_matches`). `accepted` is the part of all this that
    /// `lemma_session_serves` requires.
    pub fn startup_facts(&self)
        ensures
            self.served().raw().den() == self.served().d(),
            verified(self.served().d(), self.served().pe()),
            rule_checked::<L::Ops, R>(self.served().d(), self.served().pe(), self.step_rule()),
            name_facts(self.served().raw(), self.served().keys()),
            model_matches(self.served().model(), self.served().raw()),
            serves::accepted::<L, R>(self.served(), self.step_rule()),
    {
        proof {
            use_type_invariant(self);
        }
        self.deployment.sealed_facts();
        self.deployment.rule_facts();
        proof {
            lemma_plan_rule_facts::<L>(self.deployment.raw(), self.deployment.keys());
        }
        self.deployment.declared_facts();
        let _data = self.deployment.data();
        let _keys = self.deployment.key_forms();
        let _model = self.deployment.model_data();
        proof {
            serves::lemma_accepted::<L, R>(self.deployment, self.rule);
        }
    }

    /// The accepted deployment that the session serves.
    pub closed spec fn served(&self) -> VerifiedDeployment<'a, L> {
        self.deployment
    }

    /// The step rule.
    pub closed spec fn step_rule(&self) -> R {
        self.rule
    }

    /// The row of the deployment's decode table that describes the rule: the only one that a
    /// request may name (`control::intake::pair` takes it).
    pub fn rule_row(&self) -> (ix: RuleIx)
        ensures
            rule_of_row::<L::Ops, R>(self.served().raw(), self.step_rule(), ix),
    {
        proof {
            use_type_invariant(self);
        }
        self.rule_index
    }

    /// The accepted deployment that the session serves.
    pub fn deployment(&self) -> (r: &VerifiedDeployment<'a, L>)
        ensures
            *r == self.served(),
    {
        &self.deployment
    }

    /// The session's policy.
    pub fn policy(&self) -> &P {
        &self.policy
    }

    /// The deployment's step rule.
    pub fn rule(&self) -> (r: &R)
        ensures
            *r == self.step_rule(),
    {
        &self.rule
    }
}

/// `request_dependencies_and_leaves_valid` from its premises, for the run cut to its records
/// `0..=k`: the request map and the other leaves of the cut run (`rule_requests_ok`), the links on
/// the rewritten graph (`rule_checked`), and padding only where the graph says (`run_wf` of the
/// cut, from `unfinished_physical`).
proof fn lemma_e2e_request_dependencies_and_leaves_valid<O: OpList, R: StepRule<O>>(
    pe: SemanticsEnv,
    w: Served,
    rule: R,
    k: nat,
)
    requires
        e2e_request_dependencies::<O, R>(pe, w, rule, k),
    ensures
        request_dependencies_and_leaves_valid(
            cut_served(w, k),
            R::links(rule.words()),
            rule_place::<O, R>(rule),
            rule_request::<O, R>(rule),
        ),
{
    reveal(e2e_request_dependencies);
    reveal(rule_checked);
    lemma_cut_physical(w.d, w.r, k);
    lemma_pads_alone(optimized_graph(w.d), cut_served(w, k).r.step_graph);
    lemma_request_dependencies_and_leaves_valid(
        cut_served(w, k),
        R::links(rule.words()),
        rule_place::<O, R>(rule),
        rule_request::<O, R>(rule),
    );
}

/// **The end-to-end theorem of a run.** It is a step towards the release claim, not the claim
/// itself (`release_claim` in the core, which `execution_state/theorem/shown.rs` proves of a
/// running session). One premise, that every operation stayed in its event (`ops_in_events`, in
/// `e2e_physical`), is close to what physical safety concludes. It must not be assumed: the
/// session's lemmas prove it from what is trusted (`producer::lemma_runs_physical`).
///
/// The theorem is about a deployment that the plan verifier sealed and a run that the engine
/// served, under any policy `P`. Each conclusion has its own premise set. A fact that only one
/// conclusion needs is a condition of that conclusion alone, so a false fact about one property
/// voids no other.
///
/// Physical safety and serving speak of a run read between records: records `0..=k` have finished,
/// and a later record may be half submitted. They conclude about `cut(w.r, k)`, the run up to and
/// including record `k`. Nothing is claimed of a record after `k`, neither that its operations are
/// safe nor that they leave the memory of the records up to `k` alone. The cut's memories are those
/// of the run without the later records. They agree with the real run's on every byte that these
/// operations consult, by ownership (`lemma_cut_op_start`); the theorem does not state that
/// agreement. For a finished run and `k` its last record, `cut(w.r, k)` is `w.r`
/// (`lemma_cut_whole`), and a reachable run meets both sets (`lemma_reachable_unfinished`).
///
/// Physical safety (`e2e_physical`): every executed device operation of records `0..=k` was
/// physically safe. It needs no fact about numbers, tokens, the policy or the step rule.
///
/// Serving (`e2e_serving`): one valuation explains the cut run and equals every clean emission of
/// records `0..=k` (one with no fault and no miss among the values it was computed from).
///
/// `request_dependencies_and_leaves_valid` (`e2e_request_dependencies`), of the cut run: follow the
/// reads back from any step of a request. Every value read belongs to the request's own steps, or
/// to a shared prefix step that took the request's own rows, at a node that no request's settings
/// reach, or to padding, or to the load step.
///
/// The reference link (`e2e_reference`, which needs no run): the rewritten graph keeps the
/// reference model's exact values wherever both name one, and, if the two shape facts hold, the
/// reference names them.
///
/// The checkpoint (`weights_loaded`): every weight leaf of the reference model has the decoded
/// elements of its named tensor, in files that hash to the pinned digests (`serves_checkpoint`).
///
/// `lemma_e2e_joined`: a verified deployment and a run with the engine's facts meet the premise
/// sets at once. The set of `request_dependencies_and_leaves_valid` includes `rule_requests_ok`:
/// which steps of the run belong to which request, what they took in, and every other leaf.
pub proof fn theorem_e2e<
    P: PageReusePolicy,
    O: OpList,
    R: StepRule<O>,
    F: CheckpointFormat,
    C: CodecList,
>(pe: SemanticsEnv, w: Served, rule: R, ck: Checkpoint<F>, k: nat)
    ensures
        e2e_physical(w.d, w.r, k) ==> physical_safety_holds(w.d, cut(w.r, k)),
        e2e_serving(pe, w.sem, w.d, w.r, k) ==> serve_holds(w.sem, w.d, cut(w.r, k)),
        e2e_request_dependencies::<O, R>(pe, w, rule, k) ==> request_dependencies_and_leaves_valid(
            cut_served(w, k),
            R::links(rule.words()),
            rule_place::<O, R>(rule),
            rule_request::<O, R>(rule),
        ),
        e2e_reference(pe, w.d) ==> rewrites_keep_reference(
            pe.policy,
            w.d.reference_graph,
            w.d.cert,
        ),
        e2e_reference(pe, w.d) && exact_lens_all(pe.policy, w.d.reference_graph) && pad_slices_all(
            pe.policy,
            w.d.reference_graph,
            w.d.cert,
        ) ==> reference_names_full(pe.policy, w.d.reference_graph, w.d.cert),
        weights_loaded::<F, C>(w.d, w.r, ck) ==> serves_checkpoint::<F, C>(w.d, w.r.weights, ck),
{
    let c = cut(w.r, k);
    if e2e_physical(w.d, w.r, k) {
        reveal(e2e_physical);
        lemma_cut_physical(w.d, w.r, k);
        lemma_physical_safety(w.d, c);
        reveal(physical_safety_holds);
    }
    if e2e_serving(pe, w.sem, w.d, w.r, k) {
        reveal(e2e_serving);
        lemma_cut_serving(w.sem, w.d, w.r, k);
        lemma_serve_holds(pe, w.sem, w.d, c);
    }
    if e2e_request_dependencies::<O, R>(pe, w, rule, k) {
        lemma_e2e_request_dependencies_and_leaves_valid::<O, R>(pe, w, rule, k);
    }
    if e2e_reference(pe, w.d) {
        // The first conclusion follows from the seal and the policy check. The second also needs
        // the two shape facts.
        lemma_rewrites_keep_reference(pe.policy, w.d.reference_graph, w.d.cert);
        if exact_lens_all(pe.policy, w.d.reference_graph) && pad_slices_all(
            pe.policy,
            w.d.reference_graph,
            w.d.cert,
        ) {
            lemma_reference_names_full(pe.policy, w.d.reference_graph, w.d.cert);
        }
    }
    if weights_loaded::<F, C>(w.d, w.r, ck) {
        lemma_serves_checkpoint::<F, C>(w.d, w.r, ck);
    }
}

/// **The premise sets, for a run read between records.** An accepted deployment, a run served up to
/// record `k`, the cut run's request table and the rule's check meet `e2e_physical`, `e2e_serving`
/// and `e2e_request_dependencies` at record `k`, `e2e_reference`, and the two shape facts of the
/// reference link.
proof fn lemma_premise_sets<O: OpList, R: StepRule<O>>(pe: SemanticsEnv, w: Served, rule: R, k: nat)
    requires
        verified(w.d, pe),
        env_matches(pe, w.sem),
        unfinished_serving(w.sem, w.d, w.r, k),
        rule_requests_ok(cut_served(w, k), rule),
        rule_checked::<O, R>(w.d, pe, rule),
    ensures
        e2e_physical(w.d, w.r, k),
        e2e_serving(pe, w.sem, w.d, w.r, k),
        e2e_request_dependencies::<O, R>(pe, w, rule, k),
        e2e_reference(pe, w.d),
        exact_lens_all(pe.policy, w.d.reference_graph),
        pad_slices_all(pe.policy, w.d.reference_graph, w.d.cert),
{
    reveal(unfinished_serving);
    reveal(e2e_physical);
    reveal(e2e_serving);
    reveal(e2e_request_dependencies);
    reveal(lens_ok);
    reveal(exact_lens_all);
    reveal(pad_slices_all);
}

/// **A run that meets these facts meets all four premise sets.** The facts are a deployment that
/// the plan verifier accepted (`verified`), a finished run with `reachable` (which gives the run's
/// integer carry), the request table, and the check of the rule against the deployment. They give
/// `e2e_physical`, `e2e_serving` and `e2e_request_dependencies` at the run's last record,
/// `e2e_reference`, and the two shape facts. So the conclusions of `theorem_e2e` hold of that one
/// run: the run and its table, cut after the last record, are the run and its table
/// (`lemma_cut_whole`, `lemma_map_upto_whole`).
///
/// The run of `coral-witness-two-gpus` meets every premise of `theorem_e2e`, for given plan data,
/// model data and one checkpoint file. It is no run of a server: its plans meet `verified`, which
/// is shown of them directly, but `verify_plan` would refuse them.
///
/// Of a served run, `verified` and `rule_checked` are facts of verified startup
/// (`Session::startup_facts`).
pub proof fn lemma_e2e_joined<O: OpList, R: StepRule<O>>(pe: SemanticsEnv, w: Served, rule: R)
    requires
        verified(w.d, pe),
        env_matches(pe, w.sem),
        reachable(w.sem, w.d, w.r),
        rule_requests_ok(w, rule),
        rule_checked::<O, R>(w.d, pe, rule),
        w.r.invocations.len() > 0,
    ensures
        e2e_physical(w.d, w.r, (w.r.invocations.len() - 1) as nat),
        e2e_serving(pe, w.sem, w.d, w.r, (w.r.invocations.len() - 1) as nat),
        cut(w.r, (w.r.invocations.len() - 1) as nat) == w.r,
        cut_served(w, (w.r.invocations.len() - 1) as nat) == w,
        e2e_request_dependencies::<O, R>(pe, w, rule, (w.r.invocations.len() - 1) as nat),
        e2e_reference(pe, w.d),
        exact_lens_all(pe.policy, w.d.reference_graph),
        pad_slices_all(pe.policy, w.d.reference_graph, w.d.cert),
{
    lemma_reachable_unfinished(w.sem, w.d, w.r);
    lemma_cut_whole(w.sem, w.d, w.r);
    reveal(rule_checked);
    lemma_map_upto_whole(w, R::links(rule.words()));
    assert(cut_served(w, (w.r.invocations.len() - 1) as nat) == w);
    lemma_premise_sets::<O, R>(pe, w, rule, (w.r.invocations.len() - 1) as nat);
}

} // verus!
