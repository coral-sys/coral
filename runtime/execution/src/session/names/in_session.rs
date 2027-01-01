//! **The names of a session's run** (`lemma_session_names`): the join (`join::lemma_names_upto`)
//! applied to the session's own parts. The submitted list, the step schema, the rule's links and
//! the opened plans are those of `SessionParts`. So the session already has most of the join's
//! premises: what verified startup checked of the plans' keys (`lemma_opened_keys`), that its
//! graph's edges are the rule's, and what lineage keeps of its steps.
//!
//! What the session has to show of its records is stated by the predicates of this file. They speak
//! of records 0 to `k`, which have finished. Nothing is asked of a record in flight, or of one that
//! failed partway.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::edges::edges_fit;
#[cfg(verus_keep_ghost)]
use super::every_plan::{plan_serves, plans_serve};
#[cfg(verus_keep_ghost)]
use super::feeds::feeds_in_place;
#[cfg(verus_keep_ghost)]
use super::previous_steps::previous_step_ports_in_place;
#[cfg(verus_keep_ghost)]
use super::kept_before::prev_in;
#[cfg(verus_keep_ghost)]
use super::items::{
    frame_valued, lemma_items_listed, per_gpu_counts_agree, record_kind, unit_items_fit, ItemsAt,
};
#[cfg(verus_keep_ghost)]
use super::plan_takes::plan_takes;
use coral_spec::execution::memory::Mem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::unit_items_listed;
use super::join::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{lemma_most_shard_tokens, most_shard_tokens_in};
#[cfg(verus_keep_ghost)]
use super::served::{
    ends_served, rows_fit, rows_served, serves_at, stage_asked, stage_of, stages_serve,
};
#[cfg(verus_keep_ghost)]
use super::step_across::{lemma_names_over, lemma_none_backs};
#[cfg(verus_keep_ghost)]
use super::windows::pins_held;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links, lemma_links_of, links_of};
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::lemma_opened_keys;
#[cfg(verus_keep_ghost)]
use crate::session::producer::lemma_holds_run;
#[cfg(verus_keep_ghost)]
use crate::session::readouts::emit::output_place;
use crate::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{lemma_session_runs, session_runs};
#[cfg(verus_keep_ghost)]
use crate::session::step_records::{lemma_step_graph_holds, steps_in_turn};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::{naming_kind, InvocationKind};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{lemma_none_kept, lemma_batch_token_names};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::steps_all_give;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, links_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_units::static_bindings::units_alone_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::verified;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::windows_held;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use super::staged::ends_staged;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{plans_run, written, BodyValues};
use vstd::prelude::*;

verus! {

/// **The steps whose outputs the GPU holds when record `q` starts** (`prev_in`), from the session's
/// own list.
// verus-lint: allow(no-new-open-spec): `prev_in` at the session's fields, which the lines of the names read
pub open spec fn kept_for<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    q: int,
) -> Seq<StepId> {
    prev_in(h.kinds, h.lists.2, h.opened.0.spec_plans(), q)
}

/// The session's run as the join reads it. In every plan, the counts are in the parameters with
/// which the plans' keys count. No key counts batched requests or buffer parts, so those two have
/// no parameter here and nothing is asked of them.
///
/// The names of a copy are those of a batched request that runs no step. So the join reads a copy
/// as a record of tokens with that one request (`as_token_record`), with no output kept on the GPU.
// verus-lint: allow(no-new-open-spec): the fields, which the lines and the lemma below read alike
pub open spec fn named_run<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
) -> NamedRun {
    let n = h.opened.1.keys.parts;
    NamedRun {
        subs: h.lists.2,
        kinds: Seq::new(h.lists.2.len(), |q: int| as_token_record(h.kinds[q])),
        prev: |q: int|
            if h.kinds[q] is Copies {
                Seq::empty()
            } else {
                kept_for(h, q)
            },
        param_names: |p: nat| ParamNames::of_keys(n, h.opened.1.raw.plans@[p as int].frame.params@),
        plan_kinds: |p: nat|
            naming_kind(h.opened.0.spec_plans()[p as int].spec_plan_invocation_kind()),
        load: h.opened.1.load_plan,
        step_schema: h.steps.schema(),
        key_forms: h.opened.1.keys,
        links: h.links,
    }
}

// ---------------------------------------------------------------- The open lines
/// **Record 0 is the load record, and each record is named as its batched requests are**
/// (`records_named`): its names and steps are theirs, their chains are chains of the run's step
/// graph, its integer arguments count them, and it names the step before each batch token by that
/// graph (`kind_backs_named`). The session shows this when it builds a record
/// (`InvocationParams::of` for the counts), with lineage for the chains.
#[verifier::opaque]
pub closed spec fn names_recorded<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
) -> bool {
    &&& h.kinds.len() == h.lists.2.len() && h.kinds.len() > 0 && h.kinds[0] is Load
    &&& forall|q: int|
        0 <= q <= k && q < h.lists.2.len() ==> {
            &&& #[trigger] named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q))
            &&& batched_requests_in_step_graph(r.step_graph, h.steps.schema(), h.kinds[q])
            &&& counted(
                (named_run(h).param_names)(h.lists.2[q].plan),
                h.lists.2[q].args.ints,
                h.kinds[q],
            )
            &&& kind_backs_named(h.kinds[q], h.lists.2[q], r.step_graph, h.steps.schema())
        }
}

/// **Each record is of the kind of its opened plan.** The session shows it when it builds a record
/// (`of_kind`).
#[verifier::opaque]
pub closed spec fn kinds_opened_to<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    k: nat,
) -> bool {
    forall|q: int|
        0 <= q <= k && q < h.lists.2.len() ==> record_kind(#[trigger] h.kinds[q])
            == h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind()
}

/// **Each batched request of a record ends at a step of the rule, and each output is of an output
/// step** (`batched_requests_ended`), and one that has steps runs one of them (`rows_run`). The
/// session shows it at the link (`staged::lemma_batch_ends`,
/// `lemma_single_ends`), and later links keep it (`lemma_ends_later`).
#[verifier::opaque]
pub closed spec fn batched_requests_end_right<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
) -> bool {
    forall|q: int|
        0 <= q <= k && q < h.lists.2.len() ==> ends_staged(
            r.step_graph,
            h.links,
            #[trigger] h.kinds[q],
        ) && rows_run(h.kinds[q])
}

/// **If a plan samples each of its batch tokens, each step of each batched request gives an
/// output** (`rows_fit`). This follows from the record check (`steps_all_give`) and
/// from what verified startup says of the plan (`lemma_rows_all_give`).
#[verifier::opaque]
pub closed spec fn batched_requests_all_give<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    k: nat,
) -> bool {
    forall|q: int|
        0 <= q <= k && q < h.lists.2.len() ==> rows_fit(
            h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
            h.links,
            #[trigger] h.kinds[q],
        )
}

/// **Each step that a record runs is of a stage that its plan serves** (`rows_served`). The session
/// compares it as it sends the record, where the plan does not serve every stage of the rule.
#[verifier::opaque]
pub closed spec fn batched_requests_rows_served<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
) -> bool {
    forall|q: int|
        0 <= q <= k && q < h.lists.2.len() ==> (#[trigger] h.kinds[q] matches SubmittedAs::Tokens(
            bt,
        ) ==> rows_served(
            h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
            r.step_graph,
            bt,
        ))
}

/// **The words of the staged tables are in memory when a unit reads them** (`words_held`).
#[verifier::opaque]
pub closed spec fn words_in_place<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    words_held(h.fixed_at_startup.sem.codecs, d, r, named_run(h), k)
}

/// **Each port of a unit that reads a kept output reads the one that the step graph gives**
/// (`feeds_in_place`): the output of the step before the batch token's own, or none if the host
/// gave the token. It follows from the record check, which compared the feed table
/// (`feeds::lemma_feeds_held`).
#[verifier::opaque]
pub closed spec fn feeds_right<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    feeds_in_place(h.fixed_at_startup.sem.codecs, d, r, named_run(h), k)
}

/// **Each port of a unit that reads the step before a batch token, or before its piece, reads the
/// one that the step graph gives** (`previous_step_ports_in_place`), and none at a request's first
/// step. It follows from the words of the stores of recurrent states, by which such a port counts
/// (`previous_steps::lemma_backs_in_place`).
#[verifier::opaque]
pub closed spec fn previous_step_ports_right<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    previous_step_ports_in_place(h.fixed_at_startup.sem.codecs, d, r, named_run(h), k)
}

// ---------------------------------------------------------------- The lines, opened
/// **Equal records have equal names**: the predicates below read the submitted list, the kinds, the
/// opened plans, the graph and the links of a session, and only the step graph of a run. So a call
/// that submits nothing keeps them, and so does another run with the same step graph.
pub proof fn lemma_names_same<'a, B: Backend, K: HostKernel<B>>(
    a: SessionParts<'a, B, K>,
    b: SessionParts<'a, B, K>,
    ra: Run,
    rb: Run,
    k: nat,
)
    requires
        b.lists.2 == a.lists.2 && b.kinds == a.kinds && b.opened == a.opened,
        b.steps.schema() == a.steps.schema() && b.links == a.links,
        rb.step_graph == ra.step_graph,
    ensures
        names_recorded(b, rb, k) == names_recorded(a, ra, k),
        kinds_opened_to(b, k) == kinds_opened_to(a, k),
        batched_requests_end_right(b, rb, k) == batched_requests_end_right(a, ra, k),
        batched_requests_all_give(b, k) == batched_requests_all_give(a, k),
        batched_requests_rows_served(b, rb, k) == batched_requests_rows_served(a, ra, k),
{
    // The same step graph, rule and kind: what it says of them is not asked.
    hide(batched_requests_in_step_graph);
    lemma_recorded_lines(a, ra, k);
    lemma_recorded_lines(b, rb, k);
    lemma_kinds_lines(a, k);
    lemma_kinds_lines(b, k);
    lemma_ends_lines(a, ra, k);
    lemma_ends_lines(b, rb, k);
    lemma_all_give_lines(a, k);
    lemma_rows_served_lines(a, ra, k);
    lemma_rows_served_lines(b, rb, k);
    lemma_all_give_lines(b, k);
    assert forall|q: int|
        #![trigger kept_for(a, q)]
        #![trigger kept_for(b, q)]
        kept_for(b, q) == kept_for(a, q) by {}
}

/// **`names_recorded`, one record at a time.** For what `named_as` and
/// `batched_requests_in_step_graph` say of a record, see `lemma_named_lines` and
/// `lemma_batched_requests_lines`. The counts are from `lemma_counted_from`.
pub proof fn lemma_recorded_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    ensures
        names_recorded(h, r, k) == {
            &&& h.kinds.len() == h.lists.2.len() && h.kinds.len() > 0 && h.kinds[0] is Load
            &&& forall|q: int|
                0 <= q <= k && q < h.lists.2.len() ==> {
                    &&& #[trigger] named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q))
                    &&& batched_requests_in_step_graph(r.step_graph, h.steps.schema(), h.kinds[q])
                    &&& counted(
                        (named_run(h).param_names)(h.lists.2[q].plan),
                        h.lists.2[q].args.ints,
                        h.kinds[q],
                    )
                    &&& kind_backs_named(h.kinds[q], h.lists.2[q], r.step_graph, h.steps.schema())
                }
        },
{
    reveal(names_recorded);
}

/// `names_recorded` from its parts: one direction of `lemma_recorded_lines`, for a caller that has
/// the parts, so that it need not match them with an equation.
pub proof fn lemma_recorded_from<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    requires
        h.kinds.len() == h.lists.2.len() && h.kinds.len() > 0 && h.kinds[0] is Load,
        forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> {
                &&& #[trigger] named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q))
                &&& batched_requests_in_step_graph(r.step_graph, h.steps.schema(), h.kinds[q])
                &&& counted(
                    (named_run(h).param_names)(h.lists.2[q].plan),
                    h.lists.2[q].args.ints,
                    h.kinds[q],
                )
                &&& kind_backs_named(h.kinds[q], h.lists.2[q], r.step_graph, h.steps.schema())
            },
    ensures
        names_recorded(h, r, k),
{
    reveal(names_recorded);
}

/// **`kinds_opened_to`, one record at a time.**
pub proof fn lemma_kinds_lines<'a, B: Backend, K: HostKernel<B>>(h: SessionParts<'a, B, K>, k: nat)
    ensures
        kinds_opened_to(h, k) == (forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> record_kind(#[trigger] h.kinds[q])
                == h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind()),
{
    reveal(kinds_opened_to);
}

/// **`batched_requests_end_right`, one record at a time.**
pub proof fn lemma_ends_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    ensures
        batched_requests_end_right(h, r, k) == (forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> ends_staged(
                r.step_graph,
                h.links,
                #[trigger] h.kinds[q],
            ) && rows_run(h.kinds[q])),
{
    reveal(batched_requests_end_right);
}

/// **`batched_requests_all_give`, one record at a time.**
pub proof fn lemma_all_give_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    k: nat,
)
    ensures
        batched_requests_all_give(h, k) == (forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> rows_fit(
                h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
                h.links,
                #[trigger] h.kinds[q],
            )),
{
    reveal(batched_requests_all_give);
}

/// **`batched_requests_rows_served`, one record at a time.**
pub proof fn lemma_rows_served_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    ensures
        batched_requests_rows_served(h, r, k) == (forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> (
            #[trigger] h.kinds[q] matches SubmittedAs::Tokens(bt) ==> rows_served(
                h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
                r.step_graph,
                bt,
            ))),
{
    reveal(batched_requests_rows_served);
}

/// **`words_in_place`, one unit at a time**: what `words_held` says of the session's own records.
pub proof fn lemma_words_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        r.invocations.len() <= h.lists.2.len(),
    ensures
        words_in_place(h, d, r, k) == words_held(
            h.fixed_at_startup.sem.codecs,
            d,
            r,
            named_run(h),
            k,
        ),
        words_in_place(h, d, r, k) == (forall|q: int, u: int|
            0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
                ==> pins_held(
                #[trigger] unit_at(h.fixed_at_startup.sem.codecs, d, r, q, u),
                as_token_record(h.kinds[q]),
            ) && picks_named(
                h.opened.1.keys.parts,
                unit_at(h.fixed_at_startup.sem.codecs, d, r, q, u),
                as_token_record(h.kinds[q]),
            )),
{
    reveal(words_in_place);
    reveal(words_held);
    let j = named_run(h);
    assert(j.key_forms.parts == h.opened.1.keys.parts && forall|q: int|
        0 <= q < h.lists.2.len() ==> #[trigger] j.kinds[q] == as_token_record(h.kinds[q]));
}

/// **A copy is named as one batched request that runs no step**: the same names, no step, and no
/// output that the GPU holds.
proof fn lemma_named_as_batched_requests(
    sub: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
)
    requires
        named_as(sub, q, kind, prev),
    ensures
        named_as(
            sub,
            q,
            as_token_record(kind),
            if kind is Copies {
                Seq::empty()
            } else {
                prev
            },
        ),
{
    if let SubmittedAs::Copies(b) = kind {
        lemma_none_kept(b.den(), StepId(0));
        reveal(runs_none);
        lemma_no_values_named(frame_names(b.den(), StepId(0)));
        let n = frame_names(b.den(), StepId(0));
        lemma_names_over(as_token_record(kind), n, None, Seq::<StepId>::empty());
        lemma_runs_no_step(b);
        let steps = batched_requests_of_kind(kind).steps();
        assert(steps.len() == 0 && older_apart(as_token_record(kind), steps)) by {
            reveal(none_earlier);
        }
    }
}

/// **`names_recorded`, as the join and the lemmas that feed it read it.**
pub proof fn lemma_recorded_run<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    requires
        names_recorded(h, r, k),
    ensures
        ({
            let j = named_run(h);
            records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k)
        }),
{
    reveal(names_recorded);
    let j = named_run(h);
    assert forall|q: int| 0 <= q <= k && q < j.subs.len() implies {
        &&& #[trigger] named_as(j.subs[q], q, j.kinds[q], (j.prev)(q))
        &&& batched_requests_in_step_graph(r.step_graph, j.step_schema, j.kinds[q])
        &&& counted((j.param_names)(j.subs[q].plan), j.subs[q].args.ints, j.kinds[q])
        &&& kind_backs_named(j.kinds[q], j.subs[q], r.step_graph, j.step_schema)
    } by {
        assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
        lemma_named_as_batched_requests(h.lists.2[q], q, h.kinds[q], kept_for(h, q));
        lemma_batched_requests_lines(r.step_graph, j.step_schema, h.kinds[q]);
        lemma_batched_requests_lines(r.step_graph, j.step_schema, as_token_record(h.kinds[q]));
        if h.kinds[q] is Copies {
            lemma_copy_backs(
                h.lists.2[q],
                q,
                h.kinds[q],
                kept_for(h, q),
                r.step_graph,
                j.step_schema,
            );
        }
    }
}

/// A copy runs no step, so it names no step before one.
proof fn lemma_copy_backs(
    sub: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
    d: StepGraph,
    g: StepSchema,
)
    requires
        named_as(sub, q, kind, prev) && kind is Copies,
    ensures
        kind_backs_named(as_token_record(kind), sub, d, g),
{
    let b = kind->Copies_0;
    lemma_none_kept(b.den(), StepId(0));
    reveal(runs_none);
    lemma_no_values_named(frame_names(b.den(), StepId(0)));
    lemma_runs_no_step(b);
    assert(sub.steps =~= Seq::<StepId>::empty());
    lemma_none_backs(b, Seq::empty(), d, session_edges(g).back);
}

/// The predicates about the kinds, the ends and the outputs, as the join reads them.
proof fn lemma_kinds_run<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    requires
        kinds_opened_to(h, k) && batched_requests_end_right(h, r, k)
            && batched_requests_rows_served(h, r, k),
        names_recorded(h, r, k),
        plans_serve(h.opened.0.spec_plans(), h.opened.1.keys, h.links),
        forall|q: int|
            0 <= q < h.lists.2.len() ==> (#[trigger] h.lists.2[q]).plan
                < h.opened.0.spec_plans().len(),
    ensures
        kinds_fit(named_run(h), k) && batched_requests_ended(r, named_run(h), k)
            && batched_requests_rowed(r, named_run(h), k),
{
    let j = named_run(h);
    let ps = h.opened.0.spec_plans();
    lemma_recorded_lines(h, r, k);
    reveal(kinds_opened_to);
    reveal(batched_requests_end_right);
    reveal(batched_requests_rows_served);
    assert(kinds_fit(j, k)) by {
        reveal(kinds_fit);
        assert forall|q: int| 0 <= q <= k && q < j.subs.len() implies record_kind(
            #[trigger] j.kinds[q],
        ) == (j.plan_kinds)(j.subs[q].plan) && !(j.kinds[q] is Copies) by {
            assert(record_kind(h.kinds[q])
                == ps[h.lists.2[q].plan as int].spec_plan_invocation_kind());
        }
    }
    assert(batched_requests_ended(r, j, k)) by {
        reveal(batched_requests_ended);
        reveal(ends_staged);
        assert forall|q: int| 0 <= q <= k && q < j.subs.len() implies ends_staged(
            r.step_graph,
            j.links,
            #[trigger] j.kinds[q],
        ) by {
            assert(ends_staged(r.step_graph, h.links, h.kinds[q]));
        }
    }
    assert(batched_requests_rowed(r, j, k)) by {
        reveal(batched_requests_rowed);
        assert forall|q: int| 0 <= q <= k && q < j.subs.len() implies (
        #[trigger] j.kinds[q] matches SubmittedAs::Tokens(bt) ==> rows_served(
            j.key_forms.plans@[j.subs[q].plan as int].stages@,
            r.step_graph,
            bt,
        ) && ends_served(j.key_forms.plans@[j.subs[q].plan as int].stages@, r.step_graph, bt)) by {
            let p = h.lists.2[q].plan as int;
            assert(record_kind(h.kinds[q]) == ps[p].spec_plan_invocation_kind());
            assert(ends_staged(r.step_graph, h.links, h.kinds[q]) && rows_run(h.kinds[q]));
            assert(plan_serves(ps, h.opened.1.keys, h.links, p)) by {
                reveal(plans_serve);
            }
            assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
            lemma_ends_served(h.opened.1.keys.plans@[p].stages@, h.links, r.step_graph, h.kinds[q]);
        }
    }
}

/// A record of tokens runs the last step of each batched request, and a copy's plan serves the
/// positions of every stage of the rule.
proof fn lemma_ends_served(p: Seq<StageUses>, l: LinksV, step_graph: StepGraph, kind: SubmittedAs)
    requires
        stages_serve(p, l, record_kind(kind)) && batched_requests_wf(kind),
        ends_staged(step_graph, l, kind) && rows_run(kind),
        kind matches SubmittedAs::Tokens(bt) ==> rows_served(p, step_graph, bt),
    ensures
        as_token_record(kind) matches SubmittedAs::Tokens(bt) ==> rows_served(p, step_graph, bt)
            && ends_served(p, step_graph, bt),
{
    reveal(rows_served);
    reveal(ends_served);
    match kind {
        SubmittedAs::Tokens(bt) => {
            reveal(rows_run);
            bt.lemma_batch();
            assert forall|s: int|
                0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len()
                    > 0 implies serves_at(
                p,
                stage_of(step_graph, bt.den()[s].chain.last()),
                Use::BatchToken,
            ) by {
                let c = bt.den()[s].chain;
                assert(c[c.len() - 1] == c.last());
                assert(serves_at(p, stage_of(step_graph, c[c.len() - 1]), Use::BatchToken));
            }
        },
        SubmittedAs::Copies(bt) => {
            reveal(ends_staged);
            reveal(stages_serve);
            bt.lemma_batch();
            // The one request of a copy runs no step.
            assert(runs_none(bt));
            reveal(runs_none);
            assert(bt.den()[0].count == 0);
            assert(rows_served(p, step_graph, bt));
            assert forall|s: int|
                0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 implies ({
                let st = stage_of(step_graph, bt.den()[s].chain.last());
                serves_at(p, st, Use::Kept) && serves_at(p, st, Use::Past)
            }) by {
                let st = stage_of(step_graph, bt.den()[s].chain.last());
                assert(stage_asked(l, p, InvocationKind::Copies, st, Use::Kept));
                assert(stage_asked(l, p, InvocationKind::Copies, st, Use::Past));
            }
        },
        _ => {},
    }
}

/// **`feeds_right`, as the names proof reads it.**
pub proof fn lemma_feeds_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
)
    ensures
        feeds_right(h, d, r, k) == feeds_in_place(
            h.fixed_at_startup.sem.codecs,
            d,
            r,
            named_run(h),
            k,
        ),
{
    reveal(feeds_right);
}

/// **`previous_step_ports_right`, as the names proof reads it.**
pub proof fn lemma_backs_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
)
    ensures
        previous_step_ports_right(h, d, r, k) == previous_step_ports_in_place(
            h.fixed_at_startup.sem.codecs,
            d,
            r,
            named_run(h),
            k,
        ),
{
    reveal(previous_step_ports_right);
}

/// **The counts of a record, by the parameters of the plans' keys.** The record's own parameter
/// names `n` agree with those for the counts that a key can use (`params_opened`). The arguments
/// have no parameter past the plan's last one.
pub proof fn lemma_counted_from<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    p: nat,
    n: ParamNames,
    ints: IMap<ParamId, int>,
    kind: SubmittedAs,
)
    requires
        counted(n, ints, kind),
        n.counts_keys(h.opened.1.keys.parts),
        n.per_gpu_counts == h.opened.1.keys.parts.per_gpu_counts && n.each == most_shard_tokens_in(
            h.opened.1.raw.plans@[p as int].frame.params@,
            n.per_gpu_counts,
        ),
        !ints.contains_key(ParamId(u64::MAX as nat)),
    ensures
        counted((named_run(h).param_names)(p), ints, kind),
{
    reveal(rows_counted);
}

/// **No unit of record `q` computes a batch token that the record does not list**, at any memory
/// `m`: `items::lemma_items_listed` for the session's own records and its opened plans. It assumes
/// nothing about what the devices did.
pub proof fn lemma_rows_listed<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    q: int,
    u: int,
    m: Mem,
)
    requires
        names_recorded(h, r, q as nat) && kinds_opened_to(h, q as nat),
        key_forms_ok(d, h.opened.1.keys) && d == h.opened.1.raw.den(),
        0 <= q < h.lists.2.len() && h.lists.2[q].plan < d.plans.len(),
        plan_takes(
            d,
            h.opened.1.keys.parts,
            h.lists.2[q].plan,
            h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind(),
        ),
        args_ok(d, h.lists.2[q].plan, h.lists.2[q].args),
        0 <= u < d.plans[h.lists.2[q].plan as int].units.len() && contract_of(
            d,
            h.lists.2[q].plan,
            u,
        ).body.len() > 0,
    ensures
        unit_items_listed(d, h.lists.2[q], u, m),
{
    let (x, n, kind) = (h.lists.2[q], h.opened.1.keys.parts, as_token_record(h.kinds[q]));
    let prev = if h.kinds[q] is Copies {
        Seq::empty()
    } else {
        kept_for(h, q)
    };
    let at = ItemsAt {
        contract: contract_of(d, x.plan, u),
        binding: plan_unit(d, x.plan, u).binding,
        memory: m,
        args: x.args,
        frame: d.plans[x.plan as int].frame,
    };
    lemma_recorded_lines(h, r, q as nat);
    lemma_kinds_lines(h, q as nat);
    assert(named_as(x, q, h.kinds[q], kept_for(h, q)));
    lemma_named_as_batched_requests(x, q, h.kinds[q], kept_for(h, q));
    assert(record_kind(h.kinds[q])
        == h.opened.0.spec_plans()[x.plan as int].spec_plan_invocation_kind());
    assert(item_key_ok(n, at.contract, at.binding)) by {
        reveal(key_forms_ok);
        assert(plan_keys_ok(d, n, x.plan));
        reveal(plan_keys_ok);
        reveal(unit_keys_ok);
    }
    assert(unit_items_fit(n, at, kind)) by {
        reveal(plan_takes);
        assert(plan_unit(d, x.plan, u).binding == at.binding);
    }
    assert(frame_valued(at));
    assert(in_frame(at.frame, at.args.ints)) by {
        reveal(in_frame);
    }
    assert(per_gpu_counts_agree((named_run(h).param_names)(x.plan), n, at.frame)) by {
        lemma_per_gpu_counts_agree(h.opened.1.raw, n);
    }
    lemma_items_listed(n, (named_run(h).param_names)(x.plan), at, x, kind, q, prev);
    reveal(unit_items_listed);
}

/// A record of the session lists no step twice.
pub proof fn lemma_steps_listed_once<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
)
    requires
        names_recorded(h, r, q as nat) && 0 <= q < h.lists.2.len(),
    ensures
        h.lists.2[q].steps.no_duplicates(),
{
    lemma_recorded_lines(h, r, q as nat);
    assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
}

// ---------------------------------------------------------------- The step of an output
/// **An output of a record of tokens is of a step that the record runs.**
pub proof fn lemma_output_step<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
    q: int,
    i: int,
    s: StepId,
)
    requires
        names_recorded(h, r, k),
        0 <= q <= k && q < h.lists.2.len(),
        h.kinds[q] is Tokens,
        output_place(h.kinds[q], i, s),
    ensures
        h.lists.2[q].steps.contains(s),
{
    lemma_recorded_lines(h, r, k);
    assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
    if let SubmittedAs::Tokens(b) = h.kinds[q] {
        let (x, j) = choose|x: int, j: int| #[trigger]
            gives(b, x, j) && output_count_before(b, x) + j == i && s == output_step(b, x, j);
        lemma_output_runs(b, x, j);
        b.lemma_batch();
        lemma_batch_token_names(b.den(), StepId(0), x, b.requests@[x].emit_first() + j);
    }
}

/// **The output of a record of one request is of the one step that the record runs.**
pub proof fn lemma_round_step<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
    q: int,
    i: int,
    s: StepId,
)
    requires
        names_recorded(h, r, k),
        0 <= q <= k && q < h.lists.2.len(),
        h.kinds[q] is OneRequest,
        output_place(h.kinds[q], i, s),
    ensures
        h.lists.2[q].steps.contains(s),
{
    lemma_recorded_lines(h, r, k);
    assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
    assert(h.lists.2[q].steps[0] == s);
}

// ---------------------------------------------------------------- Givers
/// Each step of each batched request gives an output, in every record whose plan asks for it
/// (`every_step`).
#[verifier::opaque]
pub closed spec fn batched_requests_checked<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    k: nat,
) -> bool {
    forall|q: int|
        0 <= q <= k && q < h.lists.2.len() ==> (#[trigger] h.kinds[q] matches SubmittedAs::Tokens(
            bt,
        ) ==> h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_table_places().every_step
            ==> steps_all_give(bt))
}

/// **`batched_requests_all_give` from the record check**: a plan that samples each of its batch
/// tokens says so in its places (`batched_requests_judged`, checked by verified startup), and for
/// such a plan the record check required it of the batch.
pub(crate) proof fn lemma_rows_all_give<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        session_runs(h, pe, d, r),
        plans_run(d, h.lists.2),
        kinds_opened_to(h, k),
        batched_requests_checked(h, k),
    ensures
        batched_requests_all_give(h, k),
{
    let j = named_run(h);
    let ps = h.opened.0.spec_plans();
    lemma_session_runs(h, pe, d, r);
    lemma_opened_keys::<B, K>(h.opened.0, h.opened.1, h.host.0);
    reveal(batched_requests_all_give);
    assert forall|q: int| 0 <= q <= k && q < h.lists.2.len() implies rows_fit(
        h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
        h.links,
        #[trigger] h.kinds[q],
    ) by {
        let p = h.lists.2[q].plan as int;
        assert(0 <= p < ps.len()) by {
            reveal(plans_run);
        }
        assert(plan_serves(ps, j.key_forms, j.links, p)) by {
            reveal(plans_serve);
        }
        assert(record_kind(h.kinds[q]) == ps[p].spec_plan_invocation_kind()) by {
            reveal(kinds_opened_to);
        }
        reveal(batched_requests_checked);
    }
}

// ---------------------------------------------------------------- The lemma
/// Each plan's own bound of a GPU's rows is the one that its keys count with.
proof fn lemma_per_gpu_counts_agree(raw: DeploymentData, n: KeyParts)
    ensures
        forall|q: nat|
            #![trigger raw.den().plans[q as int]]
            q < raw.den().plans.len() ==> per_gpu_counts_agree(
                ParamNames::of_keys(n, raw.plans@[q as int].frame.params@),
                n,
                raw.den().plans[q as int].frame,
            ),
{
    assert forall|q: nat|
        #![trigger raw.den().plans[q as int]]
        q < raw.den().plans.len() implies per_gpu_counts_agree(
        ParamNames::of_keys(n, raw.plans@[q as int].frame.params@),
        n,
        raw.den().plans[q as int].frame,
    ) by {
        reveal(PlanData::den);
        lemma_most_shard_tokens(raw.plans@[q as int].frame, n.per_gpu_counts);
        assert(raw.den().plans[q as int] == raw.plans@[q as int].den());
    }
}

/// What the join asks of the plans, from what verified startup decided.
proof fn lemma_startup_names<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        links_ok(optimized_graph(d), h.links),
    ensures
        ({
            let j = named_run(h);
            &&& key_forms_ok(d, j.key_forms) && units_alone_ok(d)
            &&& windows_held(optimized_graph(d), j.links)
            &&& edges_fit(d, j.key_forms.parts, j.links, j.load)
            &&& plans_fit(d, j)
            &&& counts_named(d, j.param_names, j.key_forms.parts)
            &&& links_of(j.step_schema, j.links)
        }),
{
    let j = named_run(h);
    lemma_session_runs(h, pe, d, r);
    lemma_opened_keys::<B, K>(h.opened.0, h.opened.1, h.host.0);
    lemma_plans_fit(h.opened.1.raw, j, h.opened.0.spec_plans());
    assert(counts_named(d, j.param_names, j.key_forms.parts)) by {
        reveal(counts_named);
        lemma_per_gpu_counts_agree(h.opened.1.raw, j.key_forms.parts);
    }
    assert(links_of(j.step_schema, j.links)) by {
        lemma_holds_run(&h.sides, &h.steps, d, r);
        h.steps.lemma_schema();
        reveal(links_ok);
        reveal(device_feed_ok);
        lemma_links_of(j.step_schema, j.links);
    }
}

/// The load record runs one step, so the run's step graph holds the load step.
proof fn lemma_load_step_there<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    requires
        names_recorded(h, r, k),
        steps_in_turn(r),
        0 < r.invocations.len() == h.lists.2.len(),
        r.invocations[0].steps == h.lists.2[0].steps,
    ensures
        r.step_graph.steps.len() >= 1,
{
    lemma_recorded_lines(h, r, k);
    assert(named_as(h.lists.2[0], 0, h.kinds[0], kept_for(h, 0)));
    lemma_step_graph_holds(r, 0);
}

/// **The names of the session's records 0 to `k` are right** (`records_right`), from the predicates
/// of this file. `unfinished_physical` is the conclusion of `lemma_runs_physical`, which uses no
/// fact about names. `bodies` is what the units' inner nodes evaluated to.
pub(crate) proof fn lemma_session_names<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
    bodies: BodyValues,
)
    requires
        verified(d, pe),
        session_runs(h, pe, d, r),
        links_ok(optimized_graph(d), h.links),
        unfinished_physical(d, r, k),
        plans_run(d, h.lists.2) && r.invocations == written(d, h.lists.2, r.trace, bodies),
        0 < r.invocations.len() == h.lists.2.len(),
        r.invocations[0].steps == h.lists.2[0].steps,
        names_recorded(h, r, k),
        kinds_opened_to(h, k),
        batched_requests_end_right(h, r, k),
        batched_requests_rows_served(h, r, k),
        words_in_place(h, d, r, k),
        feeds_right(h, d, r, k),
        previous_step_ports_right(h, d, r, k),
    ensures
        records_right(h.fixed_at_startup.sem.codecs, d, r, k),
{
    let j = named_run(h);
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_startup_names(h, pe, d, r);
    lemma_load_step_there(h, r, k);
    lemma_recorded_run(h, r, k);
    assert(j.kinds[0] == h.kinds[0] && h.kinds[0] is Load && j.kinds.len() > 0) by {
        reveal(names_recorded);
    }
    lemma_opened_keys::<B, K>(h.opened.0, h.opened.1, h.host.0);
    assert forall|q: int| 0 <= q < h.lists.2.len() implies (#[trigger] h.lists.2[q]).plan
        < h.opened.0.spec_plans().len() by {
        reveal(plans_run);
    }
    lemma_kinds_run(h, r, k);
    reveal(words_in_place);
    reveal(feeds_right);
    reveal(previous_step_ports_right);
    lemma_names_upto(&h.steps, h.fixed_at_startup.sem.codecs, d, r, k, j, bodies);
}

} // verus!
