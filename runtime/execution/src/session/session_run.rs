//! **What a session holds, and what that says of its run** (`session_holds`): the state that the
//! producer lemma (`lemma_runs_reachable_prefix`) starts from. It has one part for each thing that
//! a conclusion can rest on: what was submitted (`session_runs`), the weights and the meaning
//! (`meaning_stays`), and the values (`session_values`). `SessionParts` has every part of the
//! session that a premise reads. So a premise names the session's own part, and never a value that
//! a caller makes up.
//!
//! The run is the one with the world in it (`unseen_run_parts::run_with_unseen_parts`): the
//! session's records over the trace that the devices made. The session cannot say what is in that
//! trace or what the kernels computed, so both stand in the producer's `requires`. A session is
//! read between calls: the last record may be in flight, or have failed half way.
//!
//! The request table, the delivered history and the streams are not in `SessionParts`.
//! `theorem_e2e` takes them as `w` (with `w.r == r`, `w.d == d`, `w.sem == fix.sem`) and `h`. They
//! come from the session's own invariants about that same `w`: the request table from
//! `steps_took::steps_right`, the history from `Delivery::inv`, and what a client took of its
//! stream from the emitter.
//!
//! `session_holds` also holds for a session that has just opened (no record, no step, no emission)
//! and for an idle one. The running session proves it of itself
//! (`execution_state::needs_proof::lines`).
pub mod host_values;

#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::record_below;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::run_matches_log_inputs;
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::listed;
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
use coral_runtime_runner::runner::record::kept::LoggedHostRead;
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
use coral_runtime_runner::runner::record::TransferSlots;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::Doing;
#[cfg(verus_keep_ghost)]
use crate::session::step_records::steps_in_turn;
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{record_planned, runs_subs, unit_named, works_planned};
#[cfg(verus_keep_ghost)]
use crate::session::fed_ingress::fed_at_input;
#[cfg(verus_keep_ghost)]
use crate::session::opened::rows_fit_leaf;
#[cfg(verus_keep_ghost)]
use crate::session::startup_kept::devices_of;
use crate::session::homes::opened::SessionAllocations;
use crate::session::host_writes::SessionPlaces;
use crate::session::startup_kept::FixedAtStartup;
use crate::session::pinned_ingress::LoadedWeights;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::HostWork;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links};
#[cfg(verus_keep_ghost)]
use crate::session::host_rows::{host_units_unmixed, lemma_opened_unmixed};
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{lemma_opened_row_fits, opened_ok};
use crate::session::opened_ok::OpenCtx;
use crate::session::names::SubmittedAs;
use crate::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use crate::session::producer::holds_run;
use coral_spec::serving::links::LinksV;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{env_matches, Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::execution::run::written::SubmittedInvocation;
use coral_spec::execution::run::Emission;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// The parts of a session that the premises of the producer lemma read.
pub ghost struct SessionParts<'a, B: Backend, K: HostKernel<B>> {
    /// The handles of the devices and the hosts, with their logs and the host work done
    /// (`Sides::ran`).
    pub sides: Sides<B>,
    /// The session's own staging slots on each device. Nothing here can check that they are its
    /// own, so the running session takes them from its path.
    pub slots: Seq<TransferSlots<B>>,
    /// The host kernel and the units it runs.
    pub host: (K, Seq<K::Unit>),
    /// The session's lists (`listed`): the records that it submitted, the host reads, and what was
    /// fixed when each record was submitted.
    pub lists: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    /// The kind of each submitted record, which decides its names: the load, a table update, token
    /// rows, or one request's input or step.
    pub kinds: Seq<SubmittedAs>,
    /// The steps that it linked. Its records have run the first of them.
    pub steps: Lineage,
    /// The step rule's links. The caller, which knows the rule, says that they belong to it.
    pub links: LinksV,
    /// What startup fixed for the run.
    pub fixed_at_startup: FixedAtStartup,
    /// What startup fixed for the weights: the load plan, their values, and the buffer of each
    /// entry fact with the bytes that it starts with.
    pub loaded_weights: LoadedWeights,
    /// The opened plans, with the host units of each, and the parts of the verified deployment that
    /// they were opened over.
    pub opened: (OpenedPlans<K::Unit>, OpenCtx),
    /// Where the plans' buffers are: every address range, as it is and as it was made at open.
    pub homes: SessionAllocations,
    /// Where the buffers of each record were: the homes that it ran with, and the names of the
    /// inboxes.
    pub placed: SessionPlaces,
    /// How the runner used the staging slots and outboxes: which part used which, and for what.
    pub uses: (Touches, SlotUses),
    /// The outputs that it emitted.
    pub emitted: Seq<Emission>,
}

/// The run's records are the ones the session submitted, in order: the same steps, plan, arguments
/// and names.
#[verifier::opaque]
pub closed spec fn records_are(l: Seq<SubmittedInvocation>, r: Run) -> bool {
    &&& l.len() == r.invocations.len()
    &&& forall|k: int|
        #![trigger r.invocations[k]]
        #![trigger l[k]]
        0 <= k < r.invocations.len() ==> l[k].steps == r.invocations[k].steps && l[k].plan
            == r.invocations[k].plan && l[k].args == r.invocations[k].args && l[k].names
            == r.invocations[k].names
}

/// The run executes where startup fixed: on the same devices, and record 0, if there is one, runs
/// the plan that startup fixed for it.
#[verifier::opaque]
pub closed spec fn startup_stays<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
) -> bool {
    &&& h.fixed_at_startup.devices == devices_of(h.sides.devices())
    &&& r.invocations.len() > 0 ==> r.invocations[0].plan == h.fixed_at_startup.plan
}

/// The run has the weights that startup fixed, and the claim's meaning is that of the policy
/// environment `pe`.
#[verifier::opaque]
pub closed spec fn meaning_stays<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
) -> bool {
    &&& env_matches(pe, h.fixed_at_startup.sem)
    &&& r.weights == h.fixed_at_startup.weights
}

/// **Host units computed what their kernel says**: the inner values of each unit that the host
/// kernel runs are those of the kernel's own `body` over the memory that the unit started from.
/// Nobody observes these values, so this defines them. For every other unit the world gives them,
/// and `device_ok` judges them. Without this, a finished host unit could have no inner values, and
/// would not meet its contract.
#[verifier::opaque]
pub closed spec fn host_values_named<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
) -> bool {
    forall|k: int, i: int, u: int, x: K::Unit|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
            && r.invocations[k].plan < h.opened.0.spec_plans().len() && 0 <= i
            < h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units().len()
            && #[trigger] h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units()[i].has(
        u, HostWork::Kernel(x)) ==> r.invocations[k].units[u].body_values == h.host.0.body(
            x,
            h.fixed_at_startup.sem,
            entry(r.invocations[k].units[u]),
            r.invocations[k].args,
        )
}

/// The plans were opened over this deployment, policy environment and rule, with the row form of
/// the session's step schema at the rule's input node, and the schema's edges are the rule's.
#[verifier::opaque]
pub closed spec fn opened_here<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
) -> bool {
    &&& opened_ok::<B, K>(h.opened.0, h.opened.1, h.host.0)
    &&& h.opened.1.deployment == d && h.opened.1.policy_env == pe
    &&& h.opened.1.leaves.0 == h.links && (h.opened.1.leaves.1)(h.links.input_node) == nats(
        h.steps.schema().input_form.shape@,
    )
    &&& schema_links(h.steps.schema()) == step_graph_links(h.links)
}

/// The run took in what the lines of its own steps say: at the input node exactly their rows, and
/// the engine fed exactly those that the lines call fed, and no other value. A linked step that is
/// in no record yet may have a row that the run does not hold.
#[verifier::opaque]
pub closed spec fn rows_taken<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
) -> bool {
    let t = record_below(h.steps.requests(), r.step_graph.steps.len());
    run_matches_log_inputs(r, h.links, h.fixed_at_startup.sem.codecs, t) && fed_at_input(
        r,
        h.links,
        t,
    )
}

/// **What session `h` submitted is what run `r` ran**: its logs, steps and records (`holds_run`),
/// the lists of what was submitted, the opened plans and their host units, and where it executes.
/// It says nothing of a value, so physical safety rests on this part of `session_holds` alone.
#[verifier::opaque]
pub closed spec fn session_runs<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
) -> bool {
    &&& holds_run(
        &h.sides,
        &h.steps,
        d,
        r,
    )
    // Copies run on the copy stream exactly if verified startup said so.
    &&& h.sides.uses_copy_stream() == h.opened.0.spec_uses_copy_stream()
    &&& listed(h.host, h.sides, h.lists, d) && records_are(h.lists.2, r)
    &&& startup_stays(h, r) && opened_here(h, pe, d)
    &&& works_planned(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2))
    &&& steps_in_turn(r)
}

/// **The values of run `r` are the ones that session `h` knows**: the input rows that it took in,
/// what its host units computed, and the outputs that it emitted.
#[verifier::opaque]
pub closed spec fn session_values<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
) -> bool {
    &&& rows_taken(h, r)
    &&& host_values_named(h, r)
    &&& r.emitted == h.emitted
}

/// **Run `r` of deployment `d` is the one that session `h` holds**: what the session submitted, the
/// weights and the meaning that startup fixed, and its values. It is split into three parts so that
/// each conclusion of `lemma_session_serves` takes only the ones that it needs.
#[verifier::opaque]
pub closed spec fn session_holds<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
) -> bool {
    &&& session_runs(h, pe, d, r)
    &&& meaning_stays(h, pe, r)
    &&& session_values(h, r)
}

/// What `records_are` says of each record.
pub proof fn lemma_records_are(l: Seq<SubmittedInvocation>, r: Run)
    requires
        records_are(l, r),
    ensures
        l.len() == r.invocations.len(),
        forall|k: int|
            0 <= k < l.len() ==> (#[trigger] l[k]).steps == r.invocations[k].steps && l[k].plan
                == r.invocations[k].plan && l[k].args == r.invocations[k].args && l[k].names
                == r.invocations[k].names,
{
    reveal(records_are);
}

/// `records_are` from its parts.
pub proof fn lemma_records_are_of(l: Seq<SubmittedInvocation>, r: Run)
    requires
        l.len() == r.invocations.len(),
        forall|k: int|
            0 <= k < l.len() ==> (#[trigger] l[k]).steps == r.invocations[k].steps && l[k].plan
                == r.invocations[k].plan && l[k].args == r.invocations[k].args && l[k].names
                == r.invocations[k].names,
    ensures
        records_are(l, r),
{
    reveal(records_are);
}

/// The parts of `session_runs`.
pub proof fn lemma_session_runs<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
    ensures
        holds_run(&h.sides, &h.steps, d, r),
        listed(h.host, h.sides, h.lists, d),
        records_are(h.lists.2, r),
        rows_fit_leaf(d, h.links, nats(h.steps.schema().input_form.shape@)),
        host_units_unmixed(d),
        opened_here(h, pe, d),
        opened_ok::<B, K>(h.opened.0, h.opened.1, h.host.0) && h.opened.1.deployment == d,
        h.opened.1.leaves.0 == h.links && schema_links(h.steps.schema()) == step_graph_links(
            h.links,
        ),
        h.opened.1.raw.den() == d,
        works_planned(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2)),
        r.invocations.len() == h.lists.2.len(),
        forall|q: int|
            0 <= q < h.lists.2.len() ==> (#[trigger] r.invocations[q]).plan == h.lists.2[q].plan,
        runs_subs(r, h.lists.2),
        steps_in_turn(r),
        h.fixed_at_startup.devices == devices_of(h.sides.devices()),
        r.invocations.len() > 0 ==> r.invocations[0].plan == h.fixed_at_startup.plan,
        h.sides.uses_copy_stream() == h.opened.0.spec_uses_copy_stream(),
{
    reveal(session_runs);
    reveal(startup_stays);
    reveal(opened_here);
    lemma_opened_unmixed::<B, K>(h.opened.0, h.opened.1, h.host.0);
    lemma_opened_row_fits::<B, K>(h.opened.0, h.opened.1, h.host.0);
    assert(h.opened.1.raw.den() == d) by {
        reveal(opened_ok);
    }
    reveal(records_are);
    reveal(runs_subs);
}

/// The parts of `meaning_stays`.
pub proof fn lemma_meaning_stays<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
)
    requires
        meaning_stays(h, pe, r),
    ensures
        env_matches(pe, h.fixed_at_startup.sem),
        r.weights == h.fixed_at_startup.weights,
{
    reveal(meaning_stays);
}

/// The parts of `session_values`.
pub proof fn lemma_session_values<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
)
    requires
        session_values(h, r),
    ensures
        run_matches_log_inputs(
            r,
            h.links,
            h.fixed_at_startup.sem.codecs,
            record_below(h.steps.requests(), r.step_graph.steps.len()),
        ),
        fed_at_input(r, h.links, record_below(h.steps.requests(), r.step_graph.steps.len())),
        host_values_named(h, r),
        r.emitted == h.emitted,
{
    reveal(session_values);
    reveal(rows_taken);
}

/// `session_values`, from its parts.
pub proof fn lemma_session_values_of<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
)
    requires
        run_matches_log_inputs(
            r,
            h.links,
            h.fixed_at_startup.sem.codecs,
            record_below(h.steps.requests(), r.step_graph.steps.len()),
        ),
        fed_at_input(r, h.links, record_below(h.steps.requests(), r.step_graph.steps.len())),
        host_values_named(h, r),
        r.emitted == h.emitted,
    ensures
        session_values(h, r),
{
    reveal(session_values);
    reveal(rows_taken);
}

/// `opened_here`, from its parts.
pub proof fn lemma_opened_here_of<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
)
    requires
        opened_ok::<B, K>(h.opened.0, h.opened.1, h.host.0),
        h.opened.1.deployment == d && h.opened.1.policy_env == pe,
        h.opened.1.leaves.0 == h.links,
        (h.opened.1.leaves.1)(h.links.input_node) == nats(h.steps.schema().input_form.shape@),
        schema_links(h.steps.schema()) == step_graph_links(h.links),
    ensures
        opened_here(h, pe, d),
{
    reveal(opened_here);
}

/// The three parts of `session_holds`, and what they say.
pub proof fn lemma_session_holds<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_holds(h, pe, d, r),
    ensures
        session_runs(h, pe, d, r),
        meaning_stays(h, pe, r),
        session_values(h, r),
        holds_run(&h.sides, &h.steps, d, r),
        listed(h.host, h.sides, h.lists, d),
        records_are(h.lists.2, r),
        r.invocations.len() == h.lists.2.len(),
        forall|q: int|
            0 <= q < h.lists.2.len() ==> (#[trigger] r.invocations[q]).plan == h.lists.2[q].plan,
        run_matches_log_inputs(
            r,
            h.links,
            h.fixed_at_startup.sem.codecs,
            record_below(h.steps.requests(), r.step_graph.steps.len()),
        ),
        fed_at_input(r, h.links, record_below(h.steps.requests(), r.step_graph.steps.len())),
        rows_fit_leaf(d, h.links, nats(h.steps.schema().input_form.shape@)),
        host_units_unmixed(d),
        opened_here(h, pe, d),
        opened_ok::<B, K>(h.opened.0, h.opened.1, h.host.0) && h.opened.1.deployment == d,
        h.opened.1.raw.den() == d,
        works_planned(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2)),
        runs_subs(r, h.lists.2),
        host_values_named(h, r),
        steps_in_turn(r),
        h.fixed_at_startup.devices == devices_of(h.sides.devices()),
        r.invocations.len() > 0 ==> r.invocations[0].plan == h.fixed_at_startup.plan,
        r.weights == h.fixed_at_startup.weights,
        env_matches(pe, h.fixed_at_startup.sem),
        r.emitted == h.emitted,
{
    reveal(session_holds);
    lemma_session_runs(h, pe, d, r);
    lemma_meaning_stays(h, pe, r);
    lemma_session_values(h, r);
}

/// `session_runs`, from its parts. No premise is about a value.
pub proof fn lemma_session_runs_intro<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        holds_run(&h.sides, &h.steps, d, r),
        h.sides.uses_copy_stream() == h.opened.0.spec_uses_copy_stream(),
        listed(h.host, h.sides, h.lists, d) && records_are(h.lists.2, r),
        h.fixed_at_startup.devices == devices_of(h.sides.devices()),
        r.invocations.len() > 0 ==> r.invocations[0].plan == h.fixed_at_startup.plan,
        opened_here(h, pe, d),
        works_planned(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2)),
        steps_in_turn(r),
    ensures
        session_runs(h, pe, d, r),
{
    reveal(session_runs);
    reveal(startup_stays);
}

/// `session_holds`, from its parts, for the running session's proof.
pub proof fn lemma_session_holds_intro<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        holds_run(&h.sides, &h.steps, d, r),
        h.sides.uses_copy_stream() == h.opened.0.spec_uses_copy_stream(),
        listed(h.host, h.sides, h.lists, d),
        h.lists.2.len() == r.invocations.len(),
        forall|k: int|
            0 <= k < r.invocations.len() ==> {
                let x = h.lists.2[k];
                let st = #[trigger] r.invocations[k];
                x.steps == st.steps && x.plan == st.plan && x.args == st.args && x.names == st.names
            },
        run_matches_log_inputs(
            r,
            h.links,
            h.fixed_at_startup.sem.codecs,
            record_below(h.steps.requests(), r.step_graph.steps.len()),
        ),
        fed_at_input(r, h.links, record_below(h.steps.requests(), r.step_graph.steps.len())),
        opened_here(h, pe, d),
        works_planned(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2)),
        host_values_named(h, r),
        steps_in_turn(r),
        env_matches(pe, h.fixed_at_startup.sem),
        h.fixed_at_startup.devices == devices_of(h.sides.devices()),
        r.weights == h.fixed_at_startup.weights,
        r.invocations.len() > 0 ==> r.invocations[0].plan == h.fixed_at_startup.plan,
        r.emitted == h.emitted,
    ensures
        session_holds(h, pe, d, r),
{
    reveal(session_holds);
    reveal(session_runs);
    reveal(meaning_stays);
    reveal(session_values);
    reveal(startup_stays);
    reveal(rows_taken);
    reveal(records_are);
}

/// Control of `works_planned`: if a record's host item runs a unit that its opened plan does not
/// list, the run is not the session's.
proof fn lemma_other_unit_ran<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    q: int,
    i: int,
)
    requires
        0 <= q < h.lists.0.len(),
        0 <= i < h.lists.0[q].ws.len(),
        h.lists.0[q].ws[i].work matches Doing::Host { unit, .. } && forall|n: int|
            0 <= n < h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_host_units().len()
                ==> !#[trigger] h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_host_units()[n].has(
            h.lists.0[q].ws[i].unit as int, HostWork::Kernel(h.host.1[unit as int])),
    ensures
        !session_holds(h, pe, d, r),
{
    reveal(session_holds);
    reveal(session_runs);
    reveal(works_planned);
    reveal(record_planned);
    reveal(unit_named);
    if session_holds(h, pe, d, r) {
        let l = (h.lists.0, h.lists.2);
        assert(record_planned(d, h.sides, h.host, h.opened.0, l.0[q].k, l.1[q], l.0[q].ws));
        assert(unit_named(h.opened.0, h.host.1, h.lists.2[q].plan, h.lists.0[q].ws[i]));
    }
}

/// Control of `host_values_named`: if a host unit has no inner values although its kernel computes
/// some, the run is not the session's.
proof fn lemma_empty_host_unit<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    at: (int, int, int),
    x: K::Unit,
    v: (int, int),
)
    requires
        0 <= at.0 < r.invocations.len(),
        0 <= at.2 < r.invocations[at.0].units.len(),
        r.invocations[at.0].plan < h.opened.0.spec_plans().len(),
        0 <= at.1
            < h.opened.0.spec_plans()[r.invocations[at.0].plan as int].spec_host_units().len(),
        h.opened.0.spec_plans()[r.invocations[at.0].plan as int].spec_host_units()[at.1].has(
            at.2,
            HostWork::Kernel(x),
        ),
        h.host.0.body(
            x,
            h.fixed_at_startup.sem,
            entry(r.invocations[at.0].units[at.2]),
            r.invocations[at.0].args,
        ).contains_key(v),
        r.invocations[at.0].units[at.2].body_values == IMap::<(int, int), Tensor>::empty(),
    ensures
        !session_holds(h, pe, d, r),
{
    reveal(session_holds);
    reveal(session_values);
    reveal(host_values_named);
}

/// **`host_values_named`, from its definition**, for a proof in another crate.
pub proof fn lemma_host_values_of<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
)
    requires
        forall|k: int, i: int, u: int, x: K::Unit|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                && r.invocations[k].plan < h.opened.0.spec_plans().len() && 0 <= i
                < h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units().len()
                && #[trigger] h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units()[i].has(
            u, HostWork::Kernel(x)) ==> r.invocations[k].units[u].body_values == h.host.0.body(
                x,
                h.fixed_at_startup.sem,
                entry(r.invocations[k].units[u]),
                r.invocations[k].args,
            ),
    ensures
        host_values_named(h, r),
{
    reveal(host_values_named);
}

} // verus!
