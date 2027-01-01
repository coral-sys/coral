//! **The join of `names_upto`** (`lemma_names_upto`): the names of records 0 to `k` are right
//! (`invocation_names_ok`), from what the session submitted and what verified startup checked. Its
//! clauses on items come from `items`, those on port members and on the inputs of instantiated
//! values from `windows`, and the two others (a port takes a zero only for padding, no value is
//! defined twice) from the plan's key forms. This file adds that the value which an item computes
//! is one that its stage has (`lemma_item_held`), and that the words of the pick table give the two
//! facts about picks that the other modules need (`picks_named`).
//!
//! What comes from verified startup or the session is a named premise of the lemma, and its comment
//! says who proves it. The premises defined here speak only of records 0 to `k`, which have
//! finished. The list of submitted records (`written`), `plans_run` and `invocations_args_ok` speak
//! of the whole run, including a record in flight or one that failed partway: a record's plan,
//! names and arguments are fixed before its first launch.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::items::{
    chains_once, items_ok, olds_counted, lemma_const, lemma_count_param, lemma_items_named,
    lemma_items_ok, lemma_key_item, lemma_var, picks_apart, picks_held,
};
#[cfg(verus_keep_ghost)]
use super::edges::{
    edges_fit, key_edges, lemma_session_edges, lemma_unit_reads, session_edges, unit_reads,
};
#[cfg(verus_keep_ghost)]
use super::every_plan::{plan_serves, plans_serve};
#[cfg(verus_keep_ghost)]
use super::previous_steps::{previous_step_ports_held, previous_step_ports_in_place};
#[cfg(verus_keep_ghost)]
use super::pieces::pieces_held;
#[cfg(verus_keep_ghost)]
use super::feeds::{feeds_held, feeds_in_place};
#[cfg(verus_keep_ghost)]
use super::groups_held::groups_held;
#[cfg(verus_keep_ghost)]
use super::items::{per_gpu_counts_agree, record_kind, rows_in_range, unit_items_fit, ItemsAt};
#[cfg(verus_keep_ghost)]
use super::plan_takes::{plan_takes, unit_takes};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{by_number, lemma_range_count, lemma_range_key};
#[cfg(verus_keep_ghost)]
use super::served::{
    batch_staged, ends_served, in_step_graph, lemma_names_served, older_serve, request_staged,
    rows_served, batched_requests_staged, serves_at, stage_asked, stage_of, values_staged,
    stages_serve,
};
#[cfg(verus_keep_ghost)]
use super::staged::{ends_staged, lemma_batched_requests_staged, lemma_rule_edges};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::naming_kind;
#[cfg(verus_keep_ghost)]
use super::windows::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    schema_links, schema_ok, input_edge, lemma_chain_take, lemma_chain_unique,
    lemma_step_graph_links, lemma_follow_prefix, lemma_parent_prefix, links_of, steps_follow,
    value_stage,
};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::kinds_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::{lemma_table_word, table_word, table_words};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::param_is;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{
    lemma_emitting, lemma_outputs_in_tokens, lemma_pick_output, lemma_starts_between, picks_match,
    PicksAt,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::bindings::shape_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{
    links_ok, load_edge_apart, load_stage_ok, stages_ok, weights_loaded,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::static_bindings::{lemma_unit_form, lemma_unit_members, units_alone_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_read::last_members;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{output_stage, rule_stage, windows_held};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_kinds_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::invocations_args_ok;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{BodyValues, plans_run, written};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use super::SubmittedAs;
use coral_runtime_session_tables::lineage::{Lineage, StepSchema};
use crate::session::opened_plans::PlanOpened;
use coral_runtime_table_checks::staged_facts::record_params::ParamNames;
use coral_plan_ir::data::DeploymentData;
use coral_plan_units::key_plans::KeyForms;
use coral_spec::serving::links::LinksV;
use coral_spec::model::graph::StepId;
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The session's records
/// What the session submitted, as the names proof reads it.
pub ghost struct NamedRun {
    /// The submitted records, from which the run's plan invocations are written.
    pub subs: Seq<SubmittedInvocation>,
    /// The kind of each record.
    pub kinds: Seq<SubmittedAs>,
    /// For each record, the steps whose outputs the GPU holds when it starts: those of the last
    /// record before it that wrote them, in the order of its picks (`Batch::output_steps_before`).
    pub prev: spec_fn(int) -> Seq<StepId>,
    /// The count parameters of each plan.
    pub param_names: spec_fn(nat) -> ParamNames,
    /// What the records of each plan do, as determined when the plan was opened
    /// (`PlanOpened::spec_plan_invocation_kind`).
    pub plan_kinds: spec_fn(nat) -> InvocationKind,
    /// The index of the load plan.
    pub load: int,
    /// The session's step graph.
    pub step_schema: StepSchema,
    /// What the plan verifier found about the plans' keys.
    pub key_forms: KeyForms,
    /// The decode rule's links.
    pub links: LinksV,
}

impl NamedRun {
    /// Record `q`.
    // verus-lint: allow(no-new-open-spec): the fields, which the join reads off the list
    pub open spec fn at(self, q: int) -> InvocationWithGraph {
        InvocationWithGraph {
            step_schema: self.step_schema,
            param_names: (self.param_names)(self.subs[q].plan),
            sub: self.subs[q],
            record: q,
            kind: self.kinds[q],
            prev: (self.prev)(q),
        }
    }
}

/// The world in which `names_upto` reads the run's names.
// verus-lint: allow(no-new-open-spec): the fields, as names_upto lists them
pub open spec fn names_world(cx: CodecEnv, d: Deployment, r: Run) -> EvaluationContext {
    EvaluationContext {
        operator_graph: optimized_graph(d),
        step_graph: r.step_graph,
        policy: arbitrary(),
        codecs: cx,
        ingress: r.ingress,
        weights: r.weights,
    }
}

/// Unit `u` of record `q` of the run.
// verus-lint: allow(no-new-open-spec): a name for one unit, which the premises are triggered on
pub open spec fn unit_at(cx: CodecEnv, d: Deployment, r: Run, q: int, u: int) -> NamedUnit {
    NamedUnit::of(names_world(cx, d, r), d, r.invocations[q], u)
}

// ---------------------------------------------------------------- The premises
/// In every plan the counts are in the parameters with which the plans' keys count.
/// `ParamNames::new` ensures it when the plan is opened.
#[verifier::opaque]
pub(crate) open spec fn counts_named(
    d: Deployment,
    ns: spec_fn(nat) -> ParamNames,
    n: KeyParts,
) -> bool {
    &&& forall|q: nat| (#[trigger] ns(q)).counts_keys(n)
    &&& forall|q: nat|
        q < d.plans.len() ==> per_gpu_counts_agree(#[trigger] ns(q), n, d.plans[q as int].frame)
}

/// Plan `p` fits the kind that it was opened with, its stages serve what records of that kind name,
/// and it is of the load kind exactly if it is the load plan.
#[verifier::opaque]
pub(crate) open spec fn plan_fits(d: Deployment, j: NamedRun, p: nat) -> bool {
    let kind = (j.plan_kinds)(p);
    &&& p < j.key_forms.plans@.len()
    &&& plan_takes(d, j.key_forms.parts, p, kind)
    &&& stages_serve(j.key_forms.plans@[p as int].stages@, j.links, kind)
    &&& (kind is Load <==> p == j.load)
}

/// **`plan_fits` for every plan**, decided once when the session opens (`lemma_plans_fit`).
#[verifier::opaque]
pub(crate) open spec fn plans_fit(d: Deployment, j: NamedRun) -> bool {
    forall|p: nat| p < d.plans.len() ==> #[trigger] plan_fits(d, j, p)
}

/// `plans_fit` from what verified startup checked of its opened plans `ps`.
pub(crate) proof fn lemma_plans_fit<U>(raw: DeploymentData, j: NamedRun, ps: Seq<PlanOpened<U>>)
    requires
        ps.len() == raw.den().plans.len(),
        forall|p: int|
            0 <= p < ps.len() ==> plan_takes(
                raw.den(),
                j.key_forms.parts,
                p as nat,
                (#[trigger] ps[p]).spec_plan_invocation_kind(),
            ),
        plans_serve(ps, j.key_forms, j.links),
        kinds_opened(ps, raw, j.load),
        forall|p: nat|
            p < ps.len() ==> #[trigger] (j.plan_kinds)(p) == naming_kind(
                ps[p as int].spec_plan_invocation_kind(),
            ),
    ensures
        plans_fit(raw.den(), j),
{
    reveal(plans_fit);
    assert forall|p: nat| p < raw.den().plans.len() implies #[trigger] plan_fits(
        raw.den(),
        j,
        p,
    ) by {
        reveal(plan_fits);
        reveal(plans_serve);
        reveal(kinds_opened);
        // A plan that copies fits a record with one batched request that runs no step.
        reveal(plan_takes);
        reveal(stages_serve);
        let kind = ps[p as int].spec_plan_invocation_kind();
        assert((j.plan_kinds)(p) == naming_kind(kind) && naming_kind(naming_kind(kind))
            == naming_kind(kind));
        assert(plan_serves(ps, j.key_forms, j.links, p as int));
        assert forall|s: StageId, w: Use| #[trigger]
            stage_asked(
                j.links,
                j.key_forms.plans@[p as int].stages@,
                naming_kind(kind),
                s,
                w,
            ) implies serves_at(j.key_forms.plans@[p as int].stages@, s, w) by {
            assert(stage_asked(j.links, j.key_forms.plans@[p as int].stages@, kind, s, w));
        }
    }
}

/// **Each record is of the kind that its plan was opened with.** The builder of the record shows it
/// (`InvocationParams::of` compares the two, `of_kind`). The load record and a table update have no
/// parameters, and the session runs each on its own plan. A plan opens as `Load` exactly if it is
/// the load plan (`kinds_opened`), so no later record runs that one. A copy appears here as a
/// record of tokens with the one batched request that it names (`as_token_record`).
#[verifier::opaque]
pub(crate) open spec fn kinds_fit(j: NamedRun, k: nat) -> bool {
    forall|q: int|
        0 <= q <= k && q < j.subs.len() ==> record_kind(#[trigger] j.kinds[q]) == (j.plan_kinds)(
            j.subs[q].plan,
        ) && !(j.kinds[q] is Copies)
}

/// **The last step of each batched request of a record is of a stage of the rule**, and of an
/// output stage if the request gives an output (`ends_staged`). The builder of the record shows it
/// at the link (`staged::lemma_batch_ends`, `lemma_single_ends`), and a later step graph keeps it.
#[verifier::opaque]
pub(crate) open spec fn batched_requests_ended(r: Run, j: NamedRun, k: nat) -> bool {
    forall|q: int|
        0 <= q <= k && q < j.subs.len() ==> ends_staged(
            r.step_graph,
            j.links,
            #[trigger] j.kinds[q],
        )
}

/// **Each step that a record runs is of a stage that its plan serves** (`rows_served`), and so is
/// the last step of each batched request (`ends_served`). The session compares it as it sends the
/// record.
#[verifier::opaque]
pub(crate) open spec fn batched_requests_rowed(r: Run, j: NamedRun, k: nat) -> bool {
    forall|q: int|
        0 <= q <= k && q < j.subs.len() ==> (#[trigger] j.kinds[q] matches SubmittedAs::Tokens(bt)
            ==> rows_served(j.key_forms.plans@[j.subs[q].plan as int].stages@, r.step_graph, bt)
            && ends_served(j.key_forms.plans@[j.subs[q].plan as int].stages@, r.step_graph, bt))
}

/// What the join shows of the stages of record `q`: each step that it names serves its key, each
/// output is of a stage that samples, and its steps have the load step as parent.
#[verifier::opaque]
spec fn record_staged(r: Run, j: NamedRun, q: int) -> bool {
    &&& names_served(j.key_forms, r.step_graph, j.subs[q])
    &&& picks_served(j.key_forms, r.step_graph, j.subs[q], j.kinds[q])
    &&& feeds_served(j.kinds[q], j.links, j.key_forms.plans@[j.subs[q].plan as int].stages@)
    &&& older_serve(r.step_graph, j.key_forms.plans@[j.subs[q].plan as int].stages@, j.kinds[q])
    &&& after_load(r.step_graph, j.at(q))
}

/// Each operand that reads an earlier step reads it over the session's edge for its port's key
/// (`lemma_edges_read`).
#[verifier::opaque]
spec fn edges_read(cx: CodecEnv, d: Deployment, r: Run, j: NamedRun, k: nat) -> bool {
    forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
            ==> unit_edges(#[trigger] unit_at(cx, d, r, q, u), j.step_schema, j.kinds[q])
}

/// `edges_read` for one unit.
spec fn unit_edges(x: NamedUnit, g: StepSchema, kind: SubmittedAs) -> bool {
    unit_reads(
        x.world.operator_graph.nodes,
        session_edges(g),
        x.contract,
        x.binding,
        record_kind(kind),
    )
}

/// Every member count has a value at the unit's entry (`lemma_members_known`).
#[verifier::opaque]
spec fn members_known(cx: CodecEnv, d: Deployment, r: Run, k: nat) -> bool {
    forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
            ==> members_counted(#[trigger] unit_at(cx, d, r, q, u))
}

/// **The words of the staged tables, in memory at the unit's entry**: a pinned port reads its own
/// request (`pins_held`), and a picked item is the batch token of an output's step (`picks_named`).
/// The bytes that the session staged are the batch's (`picks_match`). That they are in memory at
/// the entry takes two facts: the upload comes before each unit that reads the table, and nothing
/// in the record writes the table's bytes between the two.
#[verifier::opaque]
pub open spec fn words_held(cx: CodecEnv, d: Deployment, r: Run, j: NamedRun, k: nat) -> bool {
    forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
            ==> pins_held(#[trigger] unit_at(cx, d, r, q, u), j.kinds[q]) && picks_named(
            j.key_forms.parts,
            unit_at(cx, d, r, q, u),
            j.kinds[q],
        )
}

// ---------------------------------------------------------------- Picked rows
/// The unit's items are picks: their index is a word, and there is one for each output.
// verus-lint: allow(no-new-open-spec): three comparisons of the unit's key
pub open spec fn picked(n: KeyParts, x: NamedUnit) -> bool {
    is_const(x.binding.item_group, -2) && !by_number(x.binding.item_group, x.binding.item_index)
        && is_var(x.contract.items, Var::Param(ParamId(n.picks as nat)))
}

/// Item `i` is the batch token of output `o.1` of batched request `o.0`, which is the record's
/// output `i`.
// verus-lint: allow(no-new-open-spec): a premise of the join, which its giver shows
pub open spec fn pick_is(x: NamedUnit, bt: Batch, i: int, o: (int, int)) -> bool {
    &&& gives(bt, o.0, o.1) && output_count_before(bt, o.0) + o.1 == i
    &&& eval_affine(x.memory, x.args, seq![i], x.binding.item_index) == Some(
        output_token(bt, o.0, o.1),
    )
}

/// Item `i` is the batch token of the record's output `i`.
// verus-lint: allow(no-new-open-spec): a premise of the join, which its giver shows
pub open spec fn pick_known(x: NamedUnit, bt: Batch, i: int) -> bool {
    exists|o: (int, int)| #[trigger] pick_is(x, bt, i, o)
}

/// **Each picked item `i` is the batch token of output `i`**, and items that are old positions of a
/// batched request are positions that it has (`olds_counted`).
#[verifier::opaque]
pub open spec fn picks_named(n: KeyParts, x: NamedUnit, kind: SubmittedAs) -> bool {
    &&& kind matches SubmittedAs::Tokens(bt) ==> picked(n, x) ==> forall|i: int|
        0 <= i < output_count_before(bt, bt.requests@.len() as int) ==> #[trigger] pick_known(
            x,
            bt,
            i,
        )
    &&& olds_counted(x.at(), kind)
}

/// `picks_named` from the pick table: the items' index reads the words that the check compares.
pub(crate) proof fn lemma_picks_named(n: KeyParts, x: NamedUnit, bt: Batch, t: PicksAt)
    requires
        bt.wf(),
        table_words(x.memory, x.args, t.at, t.kind, t.entries as nat) matches Some(ws)
            && picks_match(ws, bt),
        forall|i: int|
            0 <= i < output_count_before(bt, bt.requests@.len() as int) ==> #[trigger] eval_affine(
                x.memory,
                x.args,
                seq![i],
                x.binding.item_index,
            ) == table_word(x.memory, x.args, t.at, t.kind, i),
        olds_counted(x.at(), SubmittedAs::Tokens(bt)),
    ensures
        picks_named(n, x, SubmittedAs::Tokens(bt)),
{
    reveal(picks_named);
    assert forall|i: int|
        0 <= i < output_count_before(bt, bt.requests@.len() as int) implies #[trigger] pick_known(
        x,
        bt,
        i,
    ) by {
        let ws = table_words(x.memory, x.args, t.at, t.kind, t.entries as nat)->Some_0;
        let o = lemma_pick_output(ws, bt, i);
        lemma_table_word(x.memory, x.args, t.at, t.kind, t.entries as nat, ws, i);
        assert(eval_affine(x.memory, x.args, seq![i], x.binding.item_index) == table_word(
            x.memory,
            x.args,
            t.at,
            t.kind,
            i,
        ));
        assert(pick_is(x, bt, i, o));
    }
}

/// Two picked items are two batch tokens.
proof fn lemma_picks_two(x: NamedUnit, bt: Batch, o1: (int, int), o2: (int, int), i1: int, i2: int)
    requires
        bt.wf(),
        pick_is(x, bt, i1, o1),
        pick_is(x, bt, i2, o2),
        i1 < i2,
    ensures
        eval_affine(x.memory, x.args, seq![i1], x.binding.item_index) != eval_affine(
            x.memory,
            x.args,
            seq![i2],
            x.binding.item_index,
        ),
{
    lemma_output_runs(bt, o1.0, o1.1);
    lemma_output_runs(bt, o2.0, o2.1);
    if o2.0 < o1.0 {
        lemma_emitting(bt, o2.0, o1.0);
    } else if o1.0 < o2.0 {
        lemma_starts_between(bt, o1.0 + 1, o2.0);
    }
}

/// Items that the picks' parameter counts are no run of rows from a number on, unless they are all
/// rows.
proof fn lemma_picks_no_range(n: KeyParts, k: KernelContract, b: Binding)
    requires
        item_key_ok(n, k, b),
        is_var(k.items, Var::Param(ParamId(n.picks as nat))),
    ensures
        !by_number(b.item_group, b.item_index) || batch_token_key(b.item_group, b.item_index),
{
    reveal(item_key_ok);
    lemma_range_key(b.item_group, b.item_index);
    lemma_range_count(n, k.items);
}

/// **`picks_held`, which the clauses on items need**, from the words of the pick table. If the
/// items are the batch tokens one by one, item `i` is batch token `i`.
proof fn lemma_picks_held(n: KeyParts, x: NamedUnit, kind: SubmittedAs)
    requires
        item_key_ok(n, x.contract, x.binding),
        batched_requests_wf(kind),
        picks_named(n, x, kind),
    ensures
        picks_held(n, x.at(), kind) && olds_counted(x.at(), kind),
{
    hide(eval_affine);
    reveal(picks_named);
    // No unit with rows of its own counts them by the picks' parameter.
    if is_var(x.contract.items, Var::Param(ParamId(n.picks as nat))) {
        lemma_picks_no_range(n, x.contract, x.binding);
    }
    if let SubmittedAs::Tokens(bt) = kind {
        let c = output_count_before(bt, bt.requests@.len() as int);
        let tokens = batch_steps(bt.den(), bt.den().len() as int).len() as int;
        if is_const(x.binding.item_group, -2) && is_var(
            x.contract.items,
            Var::Param(ParamId(n.picks as nat)),
        ) {
            if batch_token_key(x.binding.item_group, x.binding.item_index) {
                bt.lemma_batch();
                lemma_batch_len(bt.den(), bt.den().len() as int);
                lemma_outputs_in_tokens(bt, bt.requests@.len() as int);
                assert forall|i: int| 0 <= i < c implies #[trigger] eval_affine(
                    x.memory,
                    x.args,
                    seq![i],
                    x.binding.item_index,
                ) == Some(i) by {
                    lemma_key_item(x.at(), -2, i);
                }
            } else {
                assert(picked(n, x));
                reveal(picks_named);
                assert forall|i: int| 0 <= i < c implies (#[trigger] eval_affine(
                    x.memory,
                    x.args,
                    seq![i],
                    x.binding.item_index,
                ) matches Some(t) && 0 <= t < tokens) by {
                    assert(pick_known(x, bt, i));
                    let o = choose|o: (int, int)| #[trigger] pick_is(x, bt, i, o);
                    lemma_output_runs(bt, o.0, o.1);
                    lemma_batch_len(bt.den(), bt.den().len() as int);
                }
                assert forall|i1: int, i2: int|
                    0 <= i1 < c && 0 <= i2 < c && i1 != i2 implies #[trigger] eval_affine(
                    x.memory,
                    x.args,
                    seq![i1],
                    x.binding.item_index,
                ) != #[trigger] eval_affine(x.memory, x.args, seq![i2], x.binding.item_index) by {
                    assert(pick_known(x, bt, i1));
                    let o1 = choose|o: (int, int)| #[trigger] pick_is(x, bt, i1, o);
                    assert(pick_known(x, bt, i2));
                    let o2 = choose|o: (int, int)| #[trigger] pick_is(x, bt, i2, o);
                    if i1 < i2 {
                        lemma_picks_two(x, bt, o1, o2, i1, i2);
                    } else {
                        lemma_picks_two(x, bt, o2, o1, i2, i1);
                    }
                }
            }
            assert(picks_apart(x.at(), c, tokens));
        }
    }
}

/// A picked item names the step of its output.
proof fn lemma_pick_step(x: NamedUnit, bt: Batch, i: int, o: (int, int))
    requires
        bt.wf(),
        is_const(x.binding.item_group, -2),
        pick_is(x, bt, i, o),
        rows_named(x.names, bt.den()),
    ensures
        x.step(i) == Some(output_step(bt, o.0, o.1)),
{
    lemma_output_runs(bt, o.0, o.1);
    let b = bt.den();
    lemma_const(x.memory, x.args, seq![i], x.binding.item_group, -2);
    lemma_batch_token_names(b, StepId(0), o.0, bt.requests@[o.0].emit_first() + o.1);
    lemma_rows_named(x.names, b, ItemKey { group: -2, index: output_token(bt, o.0, o.1) });
}

/// **`picks_serve`, which the clauses on items and on port members need**: the step of a picked
/// item is of a stage that samples.
proof fn lemma_picks_serve(x: NamedUnit, rec: InvocationWithGraph, f: KeyForms)
    requires
        item_key_ok(f.parts, x.contract, x.binding),
        unit_takes(x.frame, f.parts, x.contract, x.binding, record_kind(rec.kind)),
        named_as(rec.sub, rec.record, rec.kind, rec.prev),
        x.names == rec.sub.names,
        x.args == rec.sub.args,
        counted(rec.param_names, x.args.ints, rec.kind),
        rec.param_names.picks == f.parts.picks,
        picks_named(f.parts, x, rec.kind),
        picks_served(f, x.world.step_graph, rec.sub, rec.kind),
    ensures
        picks_serve(x, f.plans@[rec.sub.plan as int].stages@),
{
    let stages = f.plans@[rec.sub.plan as int].stages@;
    if is_const(x.binding.item_group, -2) && !by_number(
        x.binding.item_group,
        x.binding.item_index,
    ) {
        reveal(item_key_ok);
        lemma_old_key(x.binding.item_group, x.binding.item_index);
        assert forall|i: int| 0 <= i < x.items() implies (#[trigger] x.step(i) matches Some(s)
            ==> serves(x.world, stages, s, Use::Pick)) by {
            lemma_pick_served(x, rec, f, i);
        }
    }
}

/// `lemma_picks_serve` for one picked item.
proof fn lemma_pick_served(x: NamedUnit, rec: InvocationWithGraph, f: KeyForms, i: int)
    requires
        picked(f.parts, x),
        unit_takes(x.frame, f.parts, x.contract, x.binding, record_kind(rec.kind)),
        named_as(rec.sub, rec.record, rec.kind, rec.prev),
        x.names == rec.sub.names,
        counted(rec.param_names, x.args.ints, rec.kind),
        rec.param_names.picks == f.parts.picks,
        picks_named(f.parts, x, rec.kind),
        picks_served(f, x.world.step_graph, rec.sub, rec.kind),
        0 <= i < x.items(),
    ensures
        x.step(i) matches Some(s) && serves(
            x.world,
            f.plans@[rec.sub.plan as int].stages@,
            s,
            Use::Pick,
        ),
{
    reveal(super::plan_takes::items_fit);
    if super::plan_takes::names_nothing(x.contract) {
        assert(!is_const(x.contract.items, 0) && !is_const(x.contract.items, 1));
    }
    match rec.kind {
        SubmittedAs::Tokens(bt) => {
            reveal(coral_runtime_table_checks::staged_facts::record_params::rows_counted);
            reveal(picks_named);
            bt.lemma_batch();
            lemma_count_param(
                x.at(),
                f.parts.picks,
                output_count_before(bt, bt.requests@.len() as int),
            );
            assert(pick_known(x, bt, i));
            let o = choose|o: (int, int)| #[trigger] pick_is(x, bt, i, o);
            lemma_tokens_named(rec.sub, rec.record, bt, rec.prev);
            lemma_pick_step(x, bt, i, o);
            assert(gives(bt, o.0, o.1));
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- The value an item computes
/// **The value that body node `at.1` of item `at.0` computes is one that its step has**: the step
/// is one of the record's, and its stage has the node.
proof fn lemma_item_held(
    x: NamedUnit,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
    at: (int, int),
)
    requires
        shape_ok(x.contract, x.binding) && item_key_ok(f.parts, x.contract, x.binding),
        items_ok(x.at(), x.names, rec.sub.steps),
        operator_graph_nodes_ok(x.world.operator_graph) && links_ok(x.world.operator_graph, l)
            && steps_follow(x.world.step_graph, l),
        stages_keep(x, f.plans@[rec.sub.plan as int].stages@),
        x.names == rec.sub.names,
        names_served(f, x.world.step_graph, rec.sub),
        picks_serve(x, f.plans@[rec.sub.plan as int].stages@),
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.body.len(),
    ensures
        body_value_id(x.memory, x.args, x.names, x.binding, at.0, at.1) matches Some(id)
            && rec.sub.steps.contains(id.step) && instantiated(
            x.world.operator_graph,
            x.world.step_graph,
            id,
        ),
{
    let stages = f.plans@[rec.sub.plan as int].stages@;
    let (i, bi) = at;
    lemma_items_named(x.at(), x.names, rec.sub.steps);
    assert(item_step(x.at().memory, x.at().args, x.names, x.at().binding, i) is Some);
    assert(x.step(i) is Some);
    let k = lemma_item_key(x, i);
    assert(names_serve(x.world, stages, x.names)) by {
        reveal(names_serve);
    }
    assert(!old_key(x.binding.item_group, x.binding.item_index)) by {
        reveal(item_key_ok);
        lemma_old_key(x.binding.item_group, x.binding.item_index);
    }
    let u = lemma_own_use(x, f.parts, stages, i, k);
    let s = x.names[k];
    let st = x.world.step_graph.steps[s.0 as int].stage;
    lemma_stage_known(x.world.operator_graph, x.world.step_graph, l, s);
    assert(stages[st.0 as int].at(u));
    assert(unit_in_stage(x.world.operator_graph.stages[StageId(st.0)], x.contract, x.binding, u));
    assert(StageId(st.0) == st);
    reveal(unit_in_stage);
    reveal(shape_ok);
    assert(x.world.operator_graph.stages[st].contains(x.binding.body_nodes[bi]));
}

// ---------------------------------------------------------------- One record
/// What the join knows of record `rec`, whose plan invocation is `st`: the premises of `items` and
/// `windows` (`units_given`), and for each unit the words of its picks.
#[verifier::opaque]
spec fn record_held(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
) -> bool {
    &&& units_given(w, d, st, rec, f.parts)
    &&& forall|u: int|
        0 <= u < st.units.len() ==> #[trigger] picks_serve(
            NamedUnit::of(w, d, st, u),
            f.plans@[st.plan as int].stages@,
        )
    &&& names_served(f, w.step_graph, rec.sub)
    &&& older_serve(w.step_graph, f.plans@[st.plan as int].stages@, rec.kind)
    &&& session_edges(rec.step_schema) == key_edges(l) && feeds_served(
        rec.kind,
        l,
        f.plans@[st.plan as int].stages@,
    )
    &&& st.plan < d.plans.len() && st.units.len() == d.plans[st.plan as int].units.len()
    &&& forall|u: int| 0 <= u < st.units.len() ==> (#[trigger] st.units[u]).args == st.args
    &&& in_frame(d.plans[st.plan as int].frame, st.args.ints)
    &&& w.operator_graph == optimized_graph(d) && key_forms_ok(d, f)
    &&& operator_graph_shape_ok(w.operator_graph) && links_ok(w.operator_graph, l) && windows_held(
        w.operator_graph,
        l,
    ) && steps_follow(w.step_graph, l)
    &&& forall|s: StepId| !#[trigger] is_pad(w.operator_graph, w.step_graph, s)
}

/// The premises of one unit, from `record_held`.
proof fn lemma_held_unit(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
    u: int,
)
    requires
        record_held(w, d, st, rec, f, l),
        0 <= u < st.units.len(),
    ensures
        unit_given(NamedUnit::of(w, d, st, u), rec, f.parts),
        picks_serve(NamedUnit::of(w, d, st, u), f.plans@[rec.sub.plan as int].stages@),
        st.names == rec.sub.names && st.args == rec.sub.args && st.steps == rec.sub.steps,
{
    reveal(record_held);
}

/// The value that body node `at.2` of item `at.1` of unit `at.0` computes.
proof fn lemma_unit_item(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
    at: (int, int, int),
)
    requires
        record_held(w, d, st, rec, f, l),
        0 <= at.0 < st.units.len(),
        0 <= at.1 < NamedUnit::of(w, d, st, at.0).items(),
        0 <= at.2 < NamedUnit::of(w, d, st, at.0).contract.body.len(),
    ensures
        ({
            let x = NamedUnit::of(w, d, st, at.0);
            body_value_id(x.memory, x.args, x.names, x.binding, at.1, at.2) matches Some(id)
                && st.steps.contains(id.step) && instantiated(w.operator_graph, w.step_graph, id)
                && !is_pad(w.operator_graph, w.step_graph, id.step)
        }),
{
    let x = NamedUnit::of(w, d, st, at.0);
    lemma_held_unit(w, d, st, rec, f, l, at.0);
    reveal(record_held);
    lemma_stages_keep(w, d, st, f, at.0);
    assert(item_key_ok(f.parts, x.contract, x.binding)) by {
        reveal(unit_keys_ok);
    }
    lemma_item_held(x, rec, f, l, (at.1, at.2));
}

/// Two items of a unit name two steps.
proof fn lemma_two_items(x: NamedUnit, steps: Seq<StepId>, i1: int, i2: int)
    requires
        items_ok(x.at(), x.names, steps),
        0 <= i1 < x.items() && 0 <= i2 < x.items() && i1 != i2,
    ensures
        x.step(i1) != x.step(i2),
{
    lemma_items_named(x.at(), x.names, steps);
    assert(item_step(x.at().memory, x.at().args, x.names, x.at().binding, i1) != item_step(
        x.at().memory,
        x.at().args,
        x.names,
        x.at().binding,
        i2,
    ));
}

/// Every item of a record computes at one of the record's steps.
proof fn lemma_items_held(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
)
    requires
        record_held(w, d, st, rec, f, l),
    ensures
        forall|u: int, i: int, bi: int|
            #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= bi < contract_of(d, st.plan, u).body.len() ==> match body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ) {
                Some(id) => st.steps.contains(id.step) && instantiated(
                    w.operator_graph,
                    w.step_graph,
                    id,
                ) && !is_pad(w.operator_graph, w.step_graph, id.step),
                None => false,
            },
{
    assert forall|u: int, i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() implies match body_value_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i,
        bi,
    ) {
        Some(id) => st.steps.contains(id.step) && instantiated(w.operator_graph, w.step_graph, id)
            && !is_pad(w.operator_graph, w.step_graph, id.step),
        None => false,
    } by {
        lemma_unit_item(w, d, st, rec, f, l, (u, i, bi));
    }
}

/// Two items of one unit of a record name two steps.
proof fn lemma_items_apart(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
)
    requires
        record_held(w, d, st, rec, f, l),
    ensures
        forall|u: int, i1: int, i2: int|
            0 <= u < st.units.len() && 0 <= i1 < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= i2 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && i1
                != i2 ==> #[trigger] item_step(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i1,
            ) != #[trigger] item_step(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i2,
            ),
{
    assert forall|u: int, i1: int, i2: int|
        0 <= u < st.units.len() && 0 <= i1 < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= i2 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && i1
            != i2 implies #[trigger] item_step(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i1,
    ) != #[trigger] item_step(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i2,
    ) by {
        lemma_held_unit(w, d, st, rec, f, l, u);
        lemma_two_items(NamedUnit::of(w, d, st, u), st.steps, i1, i2);
    }
}

/// **The names of one record are right**, from the clauses.
proof fn lemma_record_names(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationWithGraph,
    f: KeyForms,
    l: LinksV,
)
    requires
        record_held(w, d, st, rec, f, l),
    ensures
        invocation_names_ok(w, d, st),
{
    lemma_items_held(w, d, st, rec, f, l);
    lemma_items_apart(w, d, st, rec, f, l);
    reveal(record_held);
    lemma_members_exact(w, d, st, rec, f.parts);
    lemma_members_held(w, d, st, rec, f, l);
    lemma_zeros_from_keys(w, d, f, st);
    assert forall|u: int| 0 <= u < st.units.len() implies (#[trigger] plan_unit(
        d,
        st.plan,
        u,
    )).binding.body_nodes.len() == contract_of(d, st.plan, u).body.len() by {
        lemma_held_unit(w, d, st, rec, f, l, u);
        reveal(shape_ok);
    }
    lemma_rows_own_steps(rec.sub, rec.record, rec.kind, rec.prev);
    lemma_defines_from_keys(d, f, st);
    lemma_inputs_held(w, l, st);
}

// ---------------------------------------------------------------- The join
/// The steps of a batched request's chain are distinct: if two positions had the same step, they
/// would have the same chain.
proof fn lemma_chains_once(step_graph: StepGraph, g: StepSchema, kind: SubmittedAs)
    requires
        batched_requests_in_step_graph(step_graph, g, kind),
    ensures
        chains_once(kind),
{
    reveal(chains_once);
    if let SubmittedAs::Tokens(bt) = kind {
        let e = input_edge(g)->Some_0;
        assert forall|s: int| 0 <= s < bt.den().len() implies (
        #[trigger] bt.den()[s]).chain.no_duplicates() by {
            let c = bt.den()[s].chain;
            assert forall|i: int, j: int|
                0 <= i < c.len() && 0 <= j < c.len() && i != j implies c[i] != c[j] by {
                if c[i] == c[j] {
                    lemma_chain_take(step_graph, c.last(), e, c, i);
                    lemma_chain_take(step_graph, c.last(), e, c, j);
                    lemma_chain_unique(step_graph, c[i], e, c.take(i + 1), c.take(j + 1));
                    assert(c.take(i + 1).len() == i + 1 && c.take(j + 1).len() == j + 1);
                }
            }
        }
    }
}

/// The premises that `items` and `windows` need for one unit.
proof fn lemma_unit_given(x: NamedUnit, rec: InvocationWithGraph, f: KeyForms)
    requires
        unit_checked(x, f.parts),
        unit_takes(x.frame, f.parts, x.contract, x.binding, record_kind(rec.kind)),
        rows_in_range(f.parts, x.at()) && in_frame(x.frame, x.args.ints) && per_gpu_counts_agree(
            rec.param_names,
            f.parts,
            x.frame,
        ),
        unit_edges(x, rec.step_schema, rec.kind),
        members_counted(x),
        pins_held(x, rec.kind),
        feeds_held(x, rec.step_schema, rec.kind) && groups_held(x, rec.step_schema, rec.kind),
        previous_step_ports_held(x, rec.step_schema, rec.kind),
        pieces_held(x, rec.step_schema, rec.kind),
        picks_named(f.parts, x, rec.kind),
        named_as(rec.sub, rec.record, rec.kind, rec.prev),
        counted(rec.param_names, rec.sub.args.ints, rec.kind),
        picks_served(f, x.world.step_graph, rec.sub, rec.kind),
        rec.param_names.counts_keys(f.parts),
        x.names == rec.sub.names && x.args == rec.sub.args,
        batched_requests_in_step_graph(x.world.step_graph, rec.step_schema, rec.kind),
    ensures
        unit_given(x, rec, f.parts),
        picks_serve(x, f.plans@[rec.sub.plan as int].stages@),
{
    assert(item_key_ok(f.parts, x.contract, x.binding)) by {
        reveal(unit_keys_ok);
    }
    lemma_picks_held(f.parts, x, rec.kind);
    lemma_chains_once(x.world.step_graph, rec.step_schema, rec.kind);
    lemma_items_ok(f.parts, rec.param_names, x.at(), rec.sub, rec.kind, rec.record, rec.prev);
    lemma_picks_serve(x, rec, f);
}

/// Record `q` of the run is the one that the session submitted, and it has its plan's shape.
#[verifier::opaque]
spec fn record_sent(d: Deployment, r: Run, j: NamedRun, q: int) -> bool {
    let (st, sub) = (r.invocations[q], j.subs[q]);
    &&& st.steps == sub.steps && st.plan == sub.plan && st.args == sub.args && st.names == sub.names
    &&& invocation_shape_ok(d, st) && events_whole(d, st)
}

/// `record_sent` for every record.
#[verifier::opaque]
spec fn sent(d: Deployment, r: Run, j: NamedRun) -> bool {
    &&& r.invocations.len() == j.subs.len()
    &&& forall|q: int| 0 <= q < r.invocations.len() ==> #[trigger] record_sent(d, r, j, q)
}

/// The run's records are written from the session's list, so `sent` holds.
proof fn lemma_sent(d: Deployment, r: Run, j: NamedRun, bodies: BodyValues)
    requires
        plans_run(d, j.subs) && r.invocations == written(d, j.subs, r.trace, bodies),
    ensures
        sent(d, r, j),
{
    lemma_written_shape(d, j.subs, r.trace, bodies);
    reveal(sent);
    reveal(record_sent);
}

/// What `sent` says of record `q`.
proof fn lemma_record_sent(d: Deployment, r: Run, j: NamedRun, q: int)
    requires
        sent(d, r, j),
        0 <= q < r.invocations.len(),
    ensures
        r.invocations.len() == j.subs.len(),
        r.invocations[q].steps == j.subs[q].steps && r.invocations[q].plan == j.subs[q].plan
            && r.invocations[q].args == j.subs[q].args,
        r.invocations[q].names == j.subs[q].names,
        invocation_shape_ok(d, r.invocations[q]),
{
    reveal(sent);
    reveal(record_sent);
    assert(record_sent(d, r, j, q));
}

/// The optimized graph is well formed and has no padding.
#[verifier::opaque]
spec fn graph_plain(d: Deployment) -> bool {
    operator_graph_shape_ok(optimized_graph(d)) && optimized_graph(d).padding.pad is None
}

/// `graph_plain` holds for an accepted deployment.
proof fn lemma_graph_plain(d: Deployment)
    requires
        admissible_data(d.reference_graph, d.cert) && d.reference_graph.padding.pad is None,
    ensures
        graph_plain(d),
{
    lemma_derive_fields(d.reference_graph, d.cert);
    reveal(graph_plain);
}

/// Every step of the run follows only steps that the rule allows.
proof fn lemma_run_follows(steps: &Lineage, r: Run, l: LinksV)
    requires
        steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps),
        links_of(steps.schema(), l),
    ensures
        steps_follow(r.step_graph, l),
        schema_ok(steps.schema()),
{
    steps.lemma_schema();
    steps.lemma_steps_follow(l);
    lemma_follow_prefix(r.step_graph, steps.step_graph(), l);
}

/// The load stage is not one of the rule's stages, nor that of a kind of value.
proof fn lemma_load_stage(g: OperatorGraph, l: LinksV)
    requires
        links_ok(g, l),
    ensures
        !rule_stage(l, l.load_stage) && !value_stage(l, l.load_stage),
{
    reveal(links_ok);
    reveal(aux_input_kinds_ok);
    reveal(stages_ok);
    reveal(weights_loaded);
    reveal(load_stage_ok);
}

/// A step that a record of batched requests runs is of a stage of the rule, or of the stage of a
/// kind of value.
proof fn lemma_step_ruled(step_graph: StepGraph, l: LinksV, rec: InvocationWithGraph, s: StepId)
    requires
        named_as(rec.sub, rec.record, rec.kind, rec.prev),
        of_rows(rec.kind),
        batched_requests_staged(step_graph, l, rec.kind),
        rec.sub.steps.contains(s),
    ensures
        in_step_graph(step_graph, s) && (rule_stage(l, stage_of(step_graph, s)) || value_stage(
            l,
            stage_of(step_graph, s),
        )),
{
    let t = choose|t: int| 0 <= t < rec.sub.steps.len() && rec.sub.steps[t] == s;
    match rec.kind {
        SubmittedAs::Tokens(bt) => {
            bt.lemma_batch();
            let b = bt.den();
            let (y, i) = lemma_token_at(b, b.len() as int, t);
            lemma_token_names(b, StepId(0), t);
            lemma_batch_token_names(b, StepId(0), y, i);
            assert(b[y].wf());
            reveal(BatchedRequest::wf);
            assert(b[y].chain[b[y].chain.len() - b[y].count + i] == s);
            reveal(batch_staged);
        },
        SubmittedAs::OneRequest { last_step, .. } => {
            reveal(request_staged);
            if last_step.last is None {
                assert(last_step.input[t] == s);
            }
        },
        SubmittedAs::Values(bt) => {
            lemma_value_steps(bt);
            bt.lemma_batch();
            reveal(values_staged);
            assert(bt.den()[0].chain.last() == s);
        },
        _ => {},
    }
}

/// **The stages of record `q`'s steps** (`record_staged`): from the chains of its batched requests,
/// the stages at their ends and what lineage keeps of the whole step graph
/// (`lemma_batched_requests_staged`), and from what verified startup checked of the record's plan
/// (`lemma_names_served`).
proof fn lemma_record_staged(steps: &Lineage, d: Deployment, r: Run, k: nat, j: NamedRun, q: int)
    requires
        steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps)
            && r.step_graph.steps.len() >= 1,
        j.step_schema == steps.schema() && links_of(j.step_schema, j.links) && links_ok(
            optimized_graph(d),
            j.links,
        ),
        plans_fit(d, j),
        kinds_fit(j, k),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        batched_requests_ended(r, j, k),
        batched_requests_rowed(r, j, k),
        0 <= q <= k && q < j.subs.len() && j.subs[q].plan < d.plans.len(),
    ensures
        record_staged(r, j, q),
{
    let (sub, kind, rec) = (j.subs[q], j.kinds[q], j.at(q));
    assert(named_as(sub, q, kind, (j.prev)(q)));
    steps.lemma_schema();
    lemma_session_edges(j.step_schema, j.links);
    steps.lemma_steps_follow(j.links);
    lemma_follow_prefix(r.step_graph, steps.step_graph(), j.links);
    steps.lemma_load(StepId(0));
    assert(r.step_graph.steps[0] == steps.step_graph().steps[0]);
    lemma_step_graph_links(j.links);
    assert(in_step_graph(r.step_graph, StepId(0)) && stage_of(r.step_graph, StepId(0))
        == j.links.load_stage) by {
        reveal(schema_links);
        reveal(links_of);
    }
    assert(load_edge_apart(j.links)) by {
        reveal(links_ok);
        reveal(weights_loaded);
    }
    assert(ends_staged(r.step_graph, j.links, kind)) by {
        reveal(batched_requests_ended);
    }
    lemma_rule_edges(optimized_graph(d), j.links);
    lemma_batched_requests_staged(r.step_graph, j.step_schema, j.links, kind);
    assert(kind matches SubmittedAs::Tokens(bt) ==> rows_served(
        j.key_forms.plans@[sub.plan as int].stages@,
        r.step_graph,
        bt,
    ) && ends_served(j.key_forms.plans@[sub.plan as int].stages@, r.step_graph, bt)) by {
        reveal(batched_requests_rowed);
    }
    assert(sub.plan < j.key_forms.plans@.len() && stages_serve(
        j.key_forms.plans@[sub.plan as int].stages@,
        j.links,
        record_kind(kind),
    )) by {
        reveal(plans_fit);
        reveal(plan_fits);
        reveal(kinds_fit);
        assert(plan_fits(d, j, sub.plan));
        assert(record_kind(j.kinds[q]) == (j.plan_kinds)(j.subs[q].plan));
    }
    assert(!(kind is Copies)) by {
        reveal(kinds_fit);
        assert(record_kind(j.kinds[q]) == (j.plan_kinds)(j.subs[q].plan));
    }
    assert(kind_backs_named(kind, sub, r.step_graph, j.step_schema));
    lemma_names_served(j.key_forms, j.links, r.step_graph, sub, q, kind, (j.prev)(q));
    assert(feeds_served(kind, j.links, j.key_forms.plans@[sub.plan as int].stages@)) by {
        reveal(stages_serve);
        assert forall|s: StageId|
            kind is Tokens && #[trigger] output_stage(j.links, s) implies serves_at(
            j.key_forms.plans@[sub.plan as int].stages@,
            s,
            Use::Feed,
        ) by {
            assert(stage_asked(
                j.links,
                j.key_forms.plans@[sub.plan as int].stages@,
                record_kind(kind),
                s,
                Use::Feed,
            ));
        }
        assert forall|s: StageId|
            kind is Tokens && #[trigger] value_stage(j.links, s) implies serves_at(
            j.key_forms.plans@[sub.plan as int].stages@,
            s,
            Use::Value,
        ) by {
            assert(stage_asked(
                j.links,
                j.key_forms.plans@[sub.plan as int].stages@,
                record_kind(kind),
                s,
                Use::Value,
            ));
        }
    }
    lemma_load_stage(optimized_graph(d), j.links);
    assert(after_load(r.step_graph, rec)) by {
        if of_rows(kind) {
            assert forall|s: StepId| #[trigger] sub.steps.contains(s) implies parent(
                r.step_graph,
                s,
                EdgeId(j.step_schema.load_edge as nat),
            ) == Some(StepId(0)) by {
                lemma_step_ruled(r.step_graph, j.links, rec, s);
                steps.lemma_load(s);
                assert forall|i: int|
                    0 <= i < r.step_graph.steps.len() implies steps.step_graph().steps[i]
                    == r.step_graph.steps[i] by {}
                lemma_parent_prefix(
                    r.step_graph,
                    steps.step_graph(),
                    s,
                    EdgeId(j.step_schema.load_edge as nat),
                );
            }
        }
    }
    reveal(record_staged);
}

/// **Each operand that reads an earlier step reads it over the session's edge** (`edges_read`):
/// verified startup compared the edges that the plans' keys stand for with the rule's
/// (`lemma_unit_reads`), and those are the session's (`lemma_session_edges`).
proof fn lemma_edges_read(cx: CodecEnv, d: Deployment, r: Run, k: nat, j: NamedRun)
    requires
        key_forms_ok(d, j.key_forms) && links_ok(optimized_graph(d), j.links) && edges_fit(
            d,
            j.key_forms.parts,
            j.links,
            j.load,
        ),
        units_alone_ok(d),
        plans_fit(d, j),
        kinds_fit(j, k),
        schema_ok(j.step_schema) && links_of(j.step_schema, j.links),
        sent(d, r, j),
    ensures
        edges_read(cx, d, r, j, k),
{
    reveal(edges_read);
    lemma_session_edges(j.step_schema, j.links);
    assert forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u
            < r.invocations[q].units.len() implies unit_edges(
        #[trigger] unit_at(cx, d, r, q, u),
        j.step_schema,
        j.kinds[q],
    ) by {
        let p = r.invocations[q].plan;
        let kind = record_kind(j.kinds[q]);
        lemma_record_sent(d, r, j, q);
        assert(kind == (j.plan_kinds)(p) && !(kind is Copies)) by {
            reveal(kinds_fit);
            assert(record_kind(j.kinds[q]) == (j.plan_kinds)(j.subs[q].plan));
        }
        assert(plan_fits(d, j, p)) by {
            reveal(plans_fit);
        }
        lemma_unit_form(d, p, u);
        assert(plan_unit(d, p, u).binding.body_nodes.len() == contract_of(d, p, u).body.len()) by {
            reveal(shape_ok);
        }
        assert(plan_takes(d, j.key_forms.parts, p, kind) && (kind is Load <==> p == j.load)
            && serves_at(j.key_forms.plans@[p as int].stages@, j.links.load_stage, Use::Load)) by {
            reveal(plan_fits);
            reveal(stages_serve);
        }
        lemma_unit_reads(d, j.key_forms, j.links, j.load, (p, u), kind);
    }
}

/// The unit's own counts, in an invocation that ran as its contracts say.
proof fn lemma_unit_counts(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int)
    requires
        units_alone_ok(d) && invocation_physical(d, st) && 0 <= u < st.units.len(),
    ensures
        members_counted(NamedUnit::of(w, d, st, u)),
{
    let x = NamedUnit::of(w, d, st, u);
    let (k, m) = (contract_of(d, st.plan, u), entry(st.units[u]));
    assert forall|i: int, p: int|
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() implies #[trigger] members_defined(
        x.memory,
        x.args,
        x.contract.inputs[p],
        i,
    ) by {
        reveal(invocation_physical);
        lemma_unit_members(d, st, u);
        assert(members_defined(m, st.args, k.inputs[p], i));
    }
    assert forall|i: int, p: int|
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() implies #[trigger] last_members(
        x.memory,
        x.args,
        x.contract.inputs[p],
        x.binding.inputs[p],
        i,
    ) by {
        reveal(invocation_physical);
        lemma_unit_members(d, st, u);
        assert(last_members(
            m,
            st.args,
            k.inputs[p],
            plan_unit(d, st.plan, u).binding.inputs[p],
            i,
        ));
    }
}

/// **Every member count of a finished record has a value.** The plan verifier shows it for
/// a record that ran as its contracts say (`lemma_unit_members`), and each finished record did
/// (`lemma_finished_invocations`). Neither uses a fact about names. A proof that took it from
/// `invocation_names_ok` would be circular.
proof fn lemma_members_known(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        units_alone_ok(d),
        unfinished_physical(d, r, k),
    ensures
        members_known(cx, d, r, k),
{
    reveal(members_known);
    lemma_finished_invocations(d, r, k);
    assert forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u
            < r.invocations[q].units.len() implies members_counted(
        #[trigger] unit_at(cx, d, r, q, u),
    ) by {
        assert(invocation_physical(d, r.invocations[q]));
        lemma_unit_counts(names_world(cx, d, r), d, r.invocations[q], u);
    }
}

/// Each unit of the record has as many events as its contract.
spec fn events_whole(d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int|
        0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
            d,
            st.plan,
            u,
        ).events.len()
}

/// **The names of records 0 to `k` are right** (`records_right`; `lemma_names_text` states it in
/// the words of `names_upto`). `j` is what the session submitted, and `steps` the session's
/// lineage. The first group of premises is decided once, by the plan verifier and verified startup
/// (`opened_ok::lemma_opened_keys` has its clauses; `lemma_plans_fit`). In the second,
/// `unfinished_physical` is what the run did and has no fact about names. The caller must prove it
/// without `names_upto`, or the argument would be circular. The remaining premises, `links_of` of
/// the graph, `records_named` and the predicates that this file and its siblings define, are for
/// the session to show (`in_session`).
pub(crate) proof fn lemma_names_upto(
    steps: &Lineage,
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    k: nat,
    j: NamedRun,
    bodies: BodyValues,
)
    requires
// Decided once: the plans, the graph and the rule.

        admissible_data(d.reference_graph, d.cert) && d.reference_graph.padding.pad is None,
        key_forms_ok(d, j.key_forms) && units_alone_ok(d),
        links_ok(optimized_graph(d), j.links) && windows_held(optimized_graph(d), j.links),
        edges_fit(d, j.key_forms.parts, j.links, j.load),
        plans_fit(d, j),
        counts_named(d, j.param_names, j.key_forms.parts),
        // The session: its list, its steps, and what the run did.
        plans_run(d, j.subs) && r.invocations == written(d, j.subs, r.trace, bodies),
        steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps)
            && r.step_graph.steps.len() >= 1,
        unfinished_physical(d, r, k),
        j.step_schema == steps.schema() && links_of(j.step_schema, j.links),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        kinds_fit(j, k),
        batched_requests_ended(r, j, k),
        batched_requests_rowed(r, j, k),
        words_held(cx, d, r, j, k),
        feeds_in_place(cx, d, r, j, k),
        previous_step_ports_in_place(cx, d, r, j, k),
    ensures
        records_right(cx, d, r, k),
{
    lemma_graph_plain(d);
    lemma_sent(d, r, j, bodies);
    lemma_run_follows(steps, r, j.links);
    lemma_session_edges(j.step_schema, j.links);
    lemma_members_known(cx, d, r, k);
    lemma_edges_read(cx, d, r, k, j);
    lemma_records_staged(steps, d, r, k, j);
    lemma_records_right(cx, d, r, k, j);
}

/// The names of record `q` are right, as one opaque fact.
#[verifier::opaque]
spec fn record_right(cx: CodecEnv, d: Deployment, r: Run, q: int) -> bool {
    invocation_names_ok(names_world(cx, d, r), d, r.invocations[q])
}

/// **The names of records 0 to `k` are right**: the join's conclusion as one opaque fact.
/// `lemma_names_text` states it in the words of `names_upto`.
#[verifier::opaque]
pub closed spec fn records_right(cx: CodecEnv, d: Deployment, r: Run, k: nat) -> bool {
    forall|q: int| 0 <= q <= k && q < r.invocations.len() ==> #[trigger] record_right(cx, d, r, q)
}

/// `record_staged` of each record up to `k`.
#[verifier::opaque]
spec fn records_staged(r: Run, j: NamedRun, k: nat) -> bool {
    forall|q: int| 0 <= q <= k && q < r.invocations.len() ==> #[trigger] record_staged(r, j, q)
}

/// `records_staged` holds, by `lemma_record_staged`.
proof fn lemma_records_staged(steps: &Lineage, d: Deployment, r: Run, k: nat, j: NamedRun)
    requires
        steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps)
            && r.step_graph.steps.len() >= 1,
        j.step_schema == steps.schema() && links_of(j.step_schema, j.links) && links_ok(
            optimized_graph(d),
            j.links,
        ),
        plans_fit(d, j),
        kinds_fit(j, k),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        batched_requests_ended(r, j, k),
        batched_requests_rowed(r, j, k),
        sent(d, r, j),
    ensures
        records_staged(r, j, k),
{
    reveal(records_staged);
    assert forall|q: int| 0 <= q <= k && q < r.invocations.len() implies #[trigger] record_staged(
        r,
        j,
        q,
    ) by {
        lemma_record_sent(d, r, j, q);
        lemma_record_staged(steps, d, r, k, j, q);
    }
}

/// `records_right` for each record up to `k`, by `lemma_record_right`.
proof fn lemma_records_right(cx: CodecEnv, d: Deployment, r: Run, k: nat, j: NamedRun)
    requires
        graph_plain(d),
        key_forms_ok(d, j.key_forms),
        links_ok(optimized_graph(d), j.links) && windows_held(optimized_graph(d), j.links),
        units_alone_ok(d),
        counts_named(d, j.param_names, j.key_forms.parts),
        plans_fit(d, j),
        kinds_fit(j, k),
        sent(d, r, j),
        unfinished_physical(d, r, k),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        steps_follow(r.step_graph, j.links),
        session_edges(j.step_schema) == key_edges(j.links),
        records_staged(r, j, k),
        edges_read(cx, d, r, j, k),
        members_known(cx, d, r, k),
        words_held(cx, d, r, j, k),
        feeds_in_place(cx, d, r, j, k),
        previous_step_ports_in_place(cx, d, r, j, k),
    ensures
        records_right(cx, d, r, k),
{
    reveal(records_right);
    assert forall|q: int| 0 <= q <= k && q < r.invocations.len() implies #[trigger] record_right(
        cx,
        d,
        r,
        q,
    ) by {
        assert(record_staged(r, j, q)) by {
            reveal(records_staged);
        }
        lemma_record_right(cx, d, r, k, j, q);
    }
}

/// **`records_right` in the words of `names_upto`**, for the caller that folds it into that name.
/// It is a separate lemma because inside the join's proof the solver would match the quantifier
/// against its own copy.
pub(crate) proof fn lemma_names_text(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        records_right(cx, d, r, k),
    ensures
        forall|k2: int|
            0 <= k2 <= k && k2 < r.invocations.len() ==> invocation_names_ok(
                EvaluationContext {
                    operator_graph: optimized_graph(d),
                    step_graph: r.step_graph,
                    policy: arbitrary(),
                    codecs: cx,
                    ingress: r.ingress,
                    weights: r.weights,
                },
                d,
                #[trigger] r.invocations[k2],
            ),
{
    hide(invocation_names_ok);
    reveal(records_right);
    assert forall|k2: int| 0 <= k2 <= k && k2 < r.invocations.len() implies invocation_names_ok(
        names_world(cx, d, r),
        d,
        #[trigger] r.invocations[k2],
    ) by {
        assert(record_right(cx, d, r, k2));
        reveal(record_right);
    }
}

/// **The names of record `q` are right**, from what is decided once and what the run shows.
proof fn lemma_record_right(cx: CodecEnv, d: Deployment, r: Run, k: nat, j: NamedRun, q: int)
    requires
        graph_plain(d),
        key_forms_ok(d, j.key_forms),
        links_ok(optimized_graph(d), j.links) && windows_held(optimized_graph(d), j.links),
        units_alone_ok(d),
        counts_named(d, j.param_names, j.key_forms.parts),
        plans_fit(d, j),
        kinds_fit(j, k),
        sent(d, r, j),
        0 <= q <= k && q < r.invocations.len(),
        unfinished_physical(d, r, k),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        steps_follow(r.step_graph, j.links),
        session_edges(j.step_schema) == key_edges(j.links),
        record_staged(r, j, q),
        edges_read(cx, d, r, j, k),
        members_known(cx, d, r, k),
        words_held(cx, d, r, j, k),
        feeds_in_place(cx, d, r, j, k),
        previous_step_ports_in_place(cx, d, r, j, k),
    ensures
        record_right(cx, d, r, q),
{
    reveal(record_right);
    lemma_record_sent(d, r, j, q);
    assert(invocations_args_ok(d, r)) by {
        reveal(unfinished_physical);
    }
    assert(operator_graph_shape_ok(optimized_graph(d)) && optimized_graph(d).padding.pad is None)
        by {
        reveal(graph_plain);
    }
    lemma_record_held(cx, d, r, k, j, q);
    lemma_record_names(names_world(cx, d, r), d, r.invocations[q], j.at(q), j.key_forms, j.links);
}

/// What the plans alone decide for unit `u` of record `q`.
proof fn lemma_unit_known(cx: CodecEnv, d: Deployment, r: Run, k: nat, j: NamedRun, q: int, u: int)
    requires
        key_forms_ok(d, j.key_forms),
        units_alone_ok(d),
        plans_fit(d, j),
        kinds_fit(j, k),
        0 <= q <= k && q < j.subs.len(),
        r.invocations[q].plan == j.subs[q].plan && r.invocations[q].plan < d.plans.len(),
        0 <= u < d.plans[r.invocations[q].plan as int].units.len(),
    ensures
        ({
            let x = unit_at(cx, d, r, q, u);
            unit_checked(x, j.key_forms.parts) && unit_takes(
                x.frame,
                j.key_forms.parts,
                x.contract,
                x.binding,
                record_kind(j.kinds[q]),
            )
        }),
{
    let p = r.invocations[q].plan;
    let b = plan_unit(d, p, u).binding;
    assert(plan_keys_ok(d, j.key_forms.parts, p)) by {
        reveal(key_forms_ok);
    }
    assert(unit_keys_ok(optimized_graph(d).nodes, j.key_forms.parts, contract_of(d, p, u), b)) by {
        reveal(plan_keys_ok);
    }
    lemma_unit_form(d, p, u);
    assert(plan_takes(d, j.key_forms.parts, p, record_kind(j.kinds[q])) && !(j.kinds[q] is Copies))
        by {
        reveal(kinds_fit);
        reveal(plans_fit);
        reveal(plan_fits);
        assert(record_kind(j.kinds[q]) == (j.plan_kinds)(p));
        assert(plan_fits(d, j, p));
    }
    assert(unit_takes(
        d.plans[p as int].frame,
        j.key_forms.parts,
        contract_of(d, p, u),
        b,
        record_kind(j.kinds[q]),
    )) by {
        reveal(plan_takes);
    }
}

/// The premises that `items` and `windows` need for unit `u` of record `q`.
proof fn lemma_unit_ready(cx: CodecEnv, d: Deployment, r: Run, k: nat, j: NamedRun, q: int, u: int)
    requires
        operator_graph_shape_ok(optimized_graph(d)) && optimized_graph(d).padding.pad is None,
        key_forms_ok(d, j.key_forms),
        links_ok(optimized_graph(d), j.links) && windows_held(optimized_graph(d), j.links),
        units_alone_ok(d),
        counts_named(d, j.param_names, j.key_forms.parts),
        plans_fit(d, j),
        kinds_fit(j, k),
        0 <= q <= k && q < r.invocations.len() && r.invocations.len() == j.subs.len(),
        r.invocations[q].steps == j.subs[q].steps && r.invocations[q].plan == j.subs[q].plan
            && r.invocations[q].args == j.subs[q].args,
        r.invocations[q].names == j.subs[q].names,
        invocation_shape_ok(d, r.invocations[q]),
        invocations_args_ok(d, r),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        steps_follow(r.step_graph, j.links),
        session_edges(j.step_schema) == key_edges(j.links),
        record_staged(r, j, q),
        edges_read(cx, d, r, j, k),
        members_known(cx, d, r, k),
        words_held(cx, d, r, j, k),
        feeds_in_place(cx, d, r, j, k),
        previous_step_ports_in_place(cx, d, r, j, k),
        0 <= u < r.invocations[q].units.len(),
    ensures
        unit_given(unit_at(cx, d, r, q, u), j.at(q), j.key_forms.parts),
        picks_serve(unit_at(cx, d, r, q, u), j.key_forms.plans@[j.subs[q].plan as int].stages@),
{
    let x = unit_at(cx, d, r, q, u);
    let rec = j.at(q);
    lemma_unit_known(cx, d, r, k, j, q, u);
    assert(named_as(j.subs[q], q, j.kinds[q], (j.prev)(q)));
    assert(rec.param_names.counts_keys(j.key_forms.parts)) by {
        reveal(counts_named);
    }
    assert(rows_in_range(j.key_forms.parts, x.at()) && in_frame(x.frame, x.args.ints)) by {
        reveal(in_frame);
        assert(invocation_args_ok(d, r.invocations[q]));
    }
    assert(per_gpu_counts_agree(rec.param_names, j.key_forms.parts, x.frame)) by {
        reveal(counts_named);
    }
    assert(unit_edges(x, rec.step_schema, rec.kind)) by {
        reveal(edges_read);
    }
    assert(members_counted(x)) by {
        reveal(members_known);
    }
    assert(pins_held(x, rec.kind) && picks_named(j.key_forms.parts, x, rec.kind)) by {
        reveal(words_held);
    }
    assert(feeds_held(x, rec.step_schema, rec.kind) && groups_held(x, rec.step_schema, rec.kind))
        by {
        reveal(feeds_in_place);
    }
    assert(previous_step_ports_held(x, rec.step_schema, rec.kind) && pieces_held(
        x,
        rec.step_schema,
        rec.kind,
    )) by {
        reveal(previous_step_ports_in_place);
    }
    assert(picks_served(j.key_forms, r.step_graph, rec.sub, rec.kind)) by {
        reveal(record_staged);
    }
    lemma_unit_given(x, rec, j.key_forms);
}

/// `record_held` of record `q`, from the join's premises.
proof fn lemma_record_held(cx: CodecEnv, d: Deployment, r: Run, k: nat, j: NamedRun, q: int)
    requires
        operator_graph_shape_ok(optimized_graph(d)) && optimized_graph(d).padding.pad is None,
        key_forms_ok(d, j.key_forms),
        links_ok(optimized_graph(d), j.links) && windows_held(optimized_graph(d), j.links),
        units_alone_ok(d),
        counts_named(d, j.param_names, j.key_forms.parts),
        plans_fit(d, j),
        kinds_fit(j, k),
        0 <= q <= k && q < r.invocations.len() && r.invocations.len() == j.subs.len(),
        r.invocations[q].steps == j.subs[q].steps && r.invocations[q].plan == j.subs[q].plan
            && r.invocations[q].args == j.subs[q].args,
        r.invocations[q].names == j.subs[q].names,
        invocation_shape_ok(d, r.invocations[q]),
        invocations_args_ok(d, r),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        steps_follow(r.step_graph, j.links),
        session_edges(j.step_schema) == key_edges(j.links),
        record_staged(r, j, q),
        edges_read(cx, d, r, j, k),
        members_known(cx, d, r, k),
        words_held(cx, d, r, j, k),
        feeds_in_place(cx, d, r, j, k),
        previous_step_ports_in_place(cx, d, r, j, k),
    ensures
        record_held(names_world(cx, d, r), d, r.invocations[q], j.at(q), j.key_forms, j.links),
{
    let w = names_world(cx, d, r);
    let (st, rec) = (r.invocations[q], j.at(q));
    assert(named_as(j.subs[q], q, j.kinds[q], (j.prev)(q)));
    assert(record_given(r.step_graph, rec, j.key_forms.parts)) by {
        reveal(counts_named);
        reveal(record_staged);
        reveal(kinds_fit);
        assert(record_kind(j.kinds[q]) == (j.plan_kinds)(j.subs[q].plan));
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_given(
        NamedUnit::of(w, d, st, u),
        rec,
        j.key_forms.parts,
    ) by {
        lemma_unit_ready(cx, d, r, k, j, q, u);
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] picks_serve(
        NamedUnit::of(w, d, st, u),
        j.key_forms.plans@[st.plan as int].stages@,
    ) by {
        lemma_unit_ready(cx, d, r, k, j, q, u);
    }
    assert(names_served(j.key_forms, r.step_graph, rec.sub) && feeds_served(
        rec.kind,
        j.links,
        j.key_forms.plans@[st.plan as int].stages@,
    ) && older_serve(r.step_graph, j.key_forms.plans@[st.plan as int].stages@, rec.kind)) by {
        reveal(record_staged);
    }
    assert(in_frame(d.plans[st.plan as int].frame, st.args.ints)) by {
        assert(invocation_args_ok(d, st));
        reveal(in_frame);
    }
    reveal(record_held);
}

} // verus!
