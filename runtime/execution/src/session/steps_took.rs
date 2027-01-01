//! **What the steps that ran took in**, for every record: the request table, the rows at the input
//! node and the rule's values at the other leaves (`steps_right`), for a run that has the session's
//! first steps.
//!
//! After every call, whatever it answered, the session updates both of its ghosts in one way
//! (`settled`): for the steps that the records on the path's list run. A submission that failed may
//! have put none, some or all of its records on the list. Its token record either runs all the
//! linked steps or is not on the list, and the records that update the block table run none, so the
//! count says which steps are new.
//!
//! `lemma_none_ran`: a run without a step has `steps_right`. `lemma_settled`: a call that puts
//! records on the list keeps it. `lemma_moved`: so does everything that puts none there, such as a
//! link, a registration, a wait, a read or a delivery. `lemma_steps_serve`: what the claim takes of
//! it.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::fed_ingress::{fed_at_input, lemma_fed_at_input};
#[cfg(verus_keep_ghost)]
use super::input_ingress::{lemma_other_leaves_fit, other_leaves_fit};
#[cfg(verus_keep_ghost)]
use super::leaves_given::{
    askers_admitted, leaf_value_rules, leaf_due, leaf_ground, leaf_held, leaves_come, leaves_from,
    lemma_asked_first, lemma_from_same, lemma_leaves_added, lemma_leaves_later, lemma_leaves_ok,
    lemma_no_leaves, lemma_values_mean, run_leaves, value_due, values_mean, LeafValueRules,
};
#[cfg(verus_keep_ghost)]
use super::opened::{leaf_shapes, leaves_fit};
#[cfg(verus_keep_ghost)]
use super::premises::{cut_served, rule_checked};
#[cfg(verus_keep_ghost)]
use super::read_requests::{lemma_read_requests, reads_tokens_so};
#[cfg(verus_keep_ghost)]
use super::request_table::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::TokenSources;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::{seen_of, unfed_depths};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    map_agrees, step_graph_links, schema_links, in_form, lemma_agrees_at, lemma_step_graph_links,
    line, lines_in_form, record_below, reqs_later, run_matches_log_inputs, steps_asked, LineageLog,
    StepSchema,
};
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::verified;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{leaves_ok, rule_place, rule_request, rule_requests_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqSpec, RequestMap, input_value, takes_input_token};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{requests_kept, same_inputs};
use coral_runtime_plugin::plugin::StepRule;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::SemanticsEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::is_pad;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StageId, StepGraph, StepId};
use coral_spec::model::graph::ValueId;
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    keys::value_links,
    requests::{
        map::{aux_inputs_keyed, table_keyed, values_held},
        values::{held_step_input, no_value_held},
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
use vstd::prelude::*;

mod values_proof;
#[cfg(verus_keep_ghost)]
use values_proof::{lemma_values_apart, lemma_values_there};

verus! {

// ---------------------------------------------------------------- Which steps a call ran
/// How many steps the records of `l` run.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn steps_ran(l: Seq<SubmittedInvocation>) -> nat
    decreases l.len(),
{
    if l.len() == 0 {
        0
    } else {
        steps_ran(l.drop_last()) + l.last().steps.len()
    }
}

/// **What a call put on the list is what it was given, or a prefix of it.** A submission is given
/// `u` records of the block table, which run no step, then one that runs the steps `token`. The
/// load is given only the latter. The records of `l1` after those of `l0` are these, in order.
/// After an Ok all of them are there. After an error there may be any number, and the last one may
/// be only partly submitted. A record of which nothing was queued is not there.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the path to the GPUs ensures it of each call that submits
pub open spec fn listed_of(
    l0: Seq<SubmittedInvocation>,
    l1: Seq<SubmittedInvocation>,
    u: nat,
    token: Seq<StepId>,
) -> bool {
    let right = forall|i: int|
        l0.len() <= i < l1.len() ==> (#[trigger] l1[i]).steps == if i < l0.len() + u {
            Seq::empty()
        } else {
            token
        };
    l0.is_prefix_of(l1) && l1.len() <= l0.len() + u + 1 && right
}

/// **The steps that ran after a submission**: as many as before, or also those of the token record.
pub proof fn lemma_ran(
    l0: Seq<SubmittedInvocation>,
    l1: Seq<SubmittedInvocation>,
    u: nat,
    token: Seq<StepId>,
)
    requires
        listed_of(l0, l1, u, token),
    ensures
        steps_ran(l1) == if l1.len() == l0.len() + u + 1 {
            steps_ran(l0) + token.len()
        } else {
            steps_ran(l0)
        },
    decreases l1.len(),
{
    reveal(listed_of);
    if l1.len() == l0.len() {
        assert(l1 =~= l0);
    } else {
        let m = l1.drop_last();
        assert(m.subrange(0, l0.len() as int) =~= l1.subrange(0, l0.len() as int));
        assert forall|i: int| 0 <= i < m.len() implies #[trigger] m[i] == l1[i] by {}
        lemma_ran(l0, m, u, token);
        assert(l1.last() == l1[l1.len() - 1]);
    }
}

// ---------------------------------------------------------------- What the steps took in
/// What the steps that ran took in.
pub ghost struct TookIn {
    /// Every leaf value: the rows at the input node, and the rule's values at the other leaves.
    pub values: IMap<ValueId, Tensor>,
    /// The values that the engine itself fed.
    pub fed: ISet<ValueId>,
}

/// **The run holds the rule's value at every other leaf of its steps**, and nothing else besides
/// the input node (`run_leaves`). A record adds the values of its own steps when it is submitted
/// (`leaves_from`), never later.
#[verifier::opaque]
pub open spec fn leaves_right<O: OpList, R: StepRule<O>>(
    w: Served,
    rule: R,
    t: LineageLog,
) -> bool {
    run_leaves(
        w,
        R::links(rule.words()),
        leaf_value_rules::<O, R>(rule),
        first_lines(t, w.r.step_graph.steps.len()),
    )
}

/// Every leaf value the run has taken in is at a step of its step graph.
#[verifier::opaque]
pub open spec fn inputs_below(r: Run) -> bool {
    let below = forall|id: ValueId|
        #![trigger r.ingress.contains_key(id)]
        #![trigger r.engine_fed.contains(id)]
        r.ingress.contains_key(id) || r.engine_fed.contains(id) ==> id.step.0
            < r.step_graph.steps.len();
    below
}

/// The input rows that the lines of the steps from `n0` up to `n` hold, as leaf values of the run.
#[verifier::opaque]
pub open spec fn rows_from(t: LineageLog, l: LinksV, cx: CodecEnv, n0: nat, n: nat) -> IMap<
    ValueId,
    Tensor,
> {
    IMap::new(
        |id: ValueId|
            id.node == l.input_node && n0 <= id.step.0 < n && line(t.steps, id.step).token is Some,
        |id: ValueId| held_step_input(value_links(l), line(t.steps, id.step)).meaning(cx)->0,
    )
}

/// The values that the lines of the steps from `n0` up to `n` hold, each at the leaf of its kind.
#[verifier::opaque]
pub open spec fn values_from(t: LineageLog, l: LinksV, cx: CodecEnv, n0: nat, n: nat) -> IMap<
    ValueId,
    Tensor,
> {
    IMap::new(
        |id: ValueId|
            n0 <= id.step.0 < n && (line(t.steps, id.step).value matches Some(v) && v.kind
                < l.aux_input_kinds.len() && l.aux_input_kinds[v.kind as int].leaf == id.node),
        |id: ValueId| line(t.steps, id.step).value->0.data.meaning(cx)->0,
    )
}

/// The leaf values of the steps from `n0` up to `n` that the engine fed.
#[verifier::opaque]
pub open spec fn fed_from(t: LineageLog, l: LinksV, n0: nat, n: nat) -> ISet<ValueId> {
    let fed = |s: StepId| line(t.steps, s).fed;
    ISet::new(|id: ValueId| id.node == l.input_node && n0 <= id.step.0 < n && fed(id.step))
}

/// **What the run took in once the list runs its first `n` steps**, given what `w` took in: that,
/// the rows of the new lines at the input node, the rule's values at the other leaves, and the
/// values that the new lines hold. With no new step it is what `w` took in.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn took_next(s: Lineage, w: Served, l: LinksV, v: LeafValueRules, n: nat) -> TookIn {
    let (t, n0) = (s.requests(), w.r.step_graph.steps.len());
    let w2 = Served {
        r: Run {
            step_graph: StepGraph { steps: s.step_graph().steps.take(n as int), ..s.step_graph() },
            ..w.r
        },
        ..w
    };
    let old = w.r.ingress;
    TookIn {
        values: old.union_prefer_right(rows_from(t, l, w.sem.codecs, n0, n)).union_prefer_right(
            leaves_from(w2, l, v, first_lines(t, n), n0),
        ).union_prefer_right(values_from(t, l, w.sem.codecs, n0, n)),
        fed: w.r.engine_fed.union(fed_from(t, l, n0, n)),
    }
}

/// **The session's run once the list runs its first `n` steps**: `w2` has those steps, the table
/// that the lines give, and what the steps took in. This is the only assignment to the two ghosts,
/// `table` and `took`.
#[verifier::opaque]
pub open spec fn settled(
    s: Lineage,
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    n: nat,
) -> bool {
    &&& w2.d == w.d && w2.sem == w.sem
    &&& w2.r.step_graph == (StepGraph {
        steps: s.step_graph().steps.take(n as int),
        ..s.step_graph()
    })
    &&& w2.m == table_next(w.m, record_below(s.requests(), n), w2.r.step_graph, l)
    &&& w2.r.ingress == took_next(s, w, l, v, n).values && w2.r.engine_fed == took_next(
        s,
        w,
        l,
        v,
        n,
    ).fed
}

/// **The rows are right**: the run holds at the input node exactly what the lines of its steps say
/// (`run_matches_log_inputs`), and it fed exactly those that the lines call fed. It is
/// `session_run::rows_taken` without the session.
#[verifier::opaque]
pub open spec fn rows_right(w: Served, l: LinksV, t: LineageLog) -> bool {
    let x = record_below(t, w.r.step_graph.steps.len());
    run_matches_log_inputs(w.r, l, w.sem.codecs, x) && fed_at_input(w.r, l, x)
}

/// What stays of verified startup: the lineage's schema is the one that the rule's links name, and
/// the links fit the deployment.
#[verifier::opaque]
pub open spec fn steps_ground(g: StepSchema, d: Deployment, l: LinksV) -> bool {
    schema_links(g) == step_graph_links(l) && leaf_ground(d, l)
}

/// **The numbers in the rows of each registered request name its auxiliary inputs exactly where its
/// prompt has them** (`aux_inputs_keyed`). Admission shows it for a request before the request is
/// registered.
#[verifier::opaque]
pub open spec fn reqs_aux_inputs_keyed(l: LinksV, t: LineageLog) -> bool {
    forall|q: ReqId| #[trigger] t.reqs.contains_key(q) ==> aux_inputs_keyed(l, t.reqs[q])
}

/// **What each step of the run took in is right**: the rows, the request table, the other leaves,
/// and the values that steps hold.
#[verifier::opaque]
pub open spec fn steps_right(s: Lineage, w: Served, l: LinksV, v: LeafValueRules) -> bool {
    &&& w.r.step_graph.steps.is_prefix_of(s.step_graph().steps) && w.r.step_graph.group
        == l.input_edge
    &&& rows_right(w, l, s.requests())
    &&& table_right(w, l, s.requests())
    &&& run_leaves(w, l, v, first_lines(s.requests(), w.r.step_graph.steps.len()))
    &&& values_held(w, l, record_below(s.requests(), w.r.step_graph.steps.len()))
}

// ---------------------------------------------------------------- The steps of the proof
/// **At the open**: a run without a step, which took in nothing, with an empty table.
pub proof fn lemma_none_ran(s: Lineage, w: Served, l: LinksV, v: LeafValueRules)
    requires
        w.r.step_graph.steps.len() == 0 && w.r.ingress == IMap::<ValueId, Tensor>::empty()
            && w.r.engine_fed == ISet::<ValueId>::empty(),
        w.m == Map::<ReqId, ReqSpec>::empty() && w.r.step_graph.group == l.input_edge,
    ensures
        steps_right(s, w, l, v),
{
    reveal(steps_right);
    reveal(values_held);
    reveal(rows_right);
    reveal(run_matches_log_inputs);
    lemma_fed_at_input(w.r, l, record_below(s.requests(), 0));
    assert(w.r.step_graph.steps =~= s.step_graph().steps.subrange(0, 0));
    lemma_table_empty(w, l, s.requests());
    lemma_no_leaves(w, l, v, first_lines(s.requests(), 0));
}

/// **Each value that the new steps hold means something**: it is of a kind of the rule and has that
/// kind's dimensions, its bytes have a meaning in their format, and its step is not padding. This
/// is about the lines of `s` after the steps of `w`, up to step `n`. A call that links only rows
/// has no such line (`plain_lines::lemma_linked_plain`).
#[verifier::opaque]
pub open spec fn values_meant(s: Lineage, w: Served, l: LinksV, n: nat) -> bool {
    forall|x: StepId|
        w.r.step_graph.steps.len() <= x.0 < n ==> ((#[trigger] line(
            s.requests().steps,
            x,
        )).value matches Some(v) ==> v.kind < l.aux_input_kinds.len() && v.data.shape
            == l.aux_input_kinds[v.kind as int].shape && v.data.meaning(w.sem.codecs) is Some
            && !is_pad(optimized_graph(w.d), s.step_graph(), x))
}

/// The run holds, at the leaf of each step that holds a value, what the step's line says: the older
/// steps keep theirs, and the new ones have the bytes of their lines.
proof fn lemma_values_settled(
    s: Lineage,
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    n: nat,
)
    requires
        s.inv() && steps_ground(s.schema(), w.d, l) && inputs_below(w.r)
            && w.r.step_graph.steps.is_prefix_of(s.step_graph().steps),
        values_held(w, l, record_below(s.requests(), w.r.step_graph.steps.len())),
        w.r.step_graph.steps.len() <= n <= s.step_graph().steps.len(),
        settled(s, w, w2, l, v, n),
        values_meant(s, w, l, n),
    ensures
        values_held(w2, l, record_below(s.requests(), n)),
{
    lemma_values_there(s, w, w2, l, v, n);
}

/// **A call that puts records on the list keeps `steps_right`**, whether it answered Ok or failed
/// half way. `n` is how many steps the list runs after it. What the older steps took in stays, and
/// so does each request's entry; `Delivery::lemma_later` takes both. The proof needs that a row
/// consists of integers, so that it has a meaning, that a value has a meaning too (`values_meant`),
/// and that the run held no value at a step that it did not have (`inputs_below`).
pub proof fn lemma_settled(s: Lineage, w: Served, w2: Served, l: LinksV, v: LeafValueRules, n: nat)
    requires
        s.inv(),
        steps_ground(s.schema(), w.d, l),
        values_mean(l, v, s.requests(), w.sem.codecs),
        steps_right(s, w, l, v),
        s.schema().input_form.codec is Int,
        inputs_below(w.r),
        w.r.step_graph.steps.len() <= n <= s.step_graph().steps.len(),
        settled(s, w, w2, l, v, n),
        values_meant(s, w, l, n),
    ensures
        steps_right(s, w2, l, v),
        inputs_below(w2.r),
        table_whole(w2, l, s.requests()),
        requests_kept(w.m, w2.m),
        same_inputs(w.r, w2.r),
        w.r.ingress.submap_of(w2.r.ingress) && w.r.engine_fed.subset_of(w2.r.engine_fed),
{
    let (t, n0, load) = (s.requests(), w.r.step_graph.steps.len(), l.load_stage);
    let (t0, t2) = (first_lines(t, n0), first_lines(t, n));
    reveal(steps_right);
    reveal(steps_ground);
    s.lemma_lines();
    lemma_values_settled(s, w, w2, l, v, n);
    lemma_took(s, w, w2, l, v, n);
    assert(w2.r.step_graph.steps =~= s.step_graph().steps.subrange(0, n as int));
    assert(w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps)) by {
        assert(w.r.step_graph.steps =~= w2.r.step_graph.steps.subrange(0, n0 as int));
    }
    lemma_step_graph_links(l);
    s.lemma_group_edge(l);
    s.lemma_marked_below(n);
    assert(w2.m == table_next(w.m, record_below(t, n), w2.r.step_graph, l)) by {
        reveal(settled);
    }
    lemma_table_next(w, w2, l, t);
    lemma_rows_kept(s, w, w2, l, v, n);
    // The other leaves.
    lemma_first_asked(s, w.r.step_graph, l);
    lemma_first_asked(s, w2.r.step_graph, l);
    assert(t0.steps =~= t2.steps.subrange(0, n0 as int));
    assert(reqs_later(t0, t2)) by {
        reveal(reqs_later);
    }
    assert(values_mean(l, v, t2, w.sem.codecs)) by {
        reveal(values_mean);
    }
    reveal(leaf_ground);
    lemma_leaves_added(w, w2, l, v, t0, t2);
}

/// What a leaf of the settled run holds: at an old step what it held, at a new one the line's row
/// or value, or the rule's value.
pub proof fn lemma_took(s: Lineage, w: Served, w2: Served, l: LinksV, v: LeafValueRules, n: nat)
    requires
        w.r.step_graph.steps.len() <= n <= s.step_graph().steps.len() && s.requests().steps.len()
            == s.step_graph().steps.len(),
        inputs_below(w.r) && steps_ground(s.schema(), w.d, l),
        settled(s, w, w2, l, v, n),
    ensures
        w2.d == w.d && w2.sem == w.sem && w2.r.step_graph == (StepGraph {
            steps: s.step_graph().steps.take(n as int),
            ..s.step_graph()
        }),
        same_inputs(w.r, w2.r),
        w.r.ingress.submap_of(w2.r.ingress) && w.r.engine_fed.subset_of(w2.r.engine_fed),
        inputs_below(w2.r),
        leaves_come(
            w2,
            l,
            first_lines(s.requests(), n),
            leaves_from(w2, l, v, first_lines(s.requests(), n), w.r.step_graph.steps.len()),
            w.r.step_graph.steps.len(),
        ),
        forall|x: StepId|
            w.r.step_graph.steps.len() <= x.0 < n ==> {
                let (id, ln) = (#[trigger] input_value(l, x), line(s.requests().steps, x));
                &&& w2.r.ingress.contains_key(id) == (ln.token is Some) && (ln.token is Some
                    ==> w2.r.ingress[id] == held_step_input(value_links(l), ln).meaning(
                    w.sem.codecs,
                )->0)
                &&& w2.r.engine_fed.contains(id) == ln.fed
            },
        forall|id: ValueId| #[trigger]
            w2.r.engine_fed.contains(id) ==> w.r.engine_fed.contains(id) || id.node == l.input_node
                && id.step.0 < n,
{
    reveal(settled);
    reveal(inputs_below);
    reveal(same_inputs);
    reveal(leaves_come);
    reveal(rows_from);
    reveal(fed_from);
    reveal(steps_ground);
    let (t, n0) = (s.requests(), w.r.step_graph.steps.len());
    let t2 = first_lines(t, n);
    let w1 = Served { r: Run { step_graph: w2.r.step_graph, ..w.r }, ..w };
    lemma_from_same(w1, w2, l, v, (t2, t2), n0);
    let more = leaves_from(w2, l, v, t2, n0);
    assert(forall|id: ValueId| #[trigger]
        more.contains_key(id) ==> n0 <= id.step.0 < n && id.node != l.input_node) by {
        reveal(leaves_from);
    }
    let rows = rows_from(t, l, w.sem.codecs, n0, n);
    let held = values_from(t, l, w.sem.codecs, n0, n);
    assert(w2.r.ingress == w.r.ingress.union_prefer_right(rows).union_prefer_right(
        more,
    ).union_prefer_right(held));
    lemma_values_apart(w2, l, v, t, w.sem.codecs, n0, n);
    assert(leaves_come(w2, l, t2, more, n0)) by {
        assert forall|id: ValueId| #[trigger] more.contains_key(id) implies !held.contains_key(
            id,
        ) by {
            reveal(leaves_from);
        }
        assert forall|id: ValueId|
            id.step.0 >= n0 && id.node != l.input_node implies #[trigger] w2.r.ingress.contains_key(
            id,
        ) == (more.contains_key(id) || value_due(l, t2, id)) && (more.contains_key(id)
            ==> w2.r.ingress[id] == more[id]) by {
            assert(!w.r.ingress.contains_key(id) && !rows.contains_key(id));
            assert(held.contains_key(id) == value_due(l, t2, id));
        }
    }
    assert(w2.r.engine_fed == w.r.engine_fed.union(fed_from(t, l, n0, n)));
}

/// The rows of the settled run are those of the lines.
proof fn lemma_rows_kept(s: Lineage, w: Served, w2: Served, l: LinksV, v: LeafValueRules, n: nat)
    requires
        s.inv() && steps_ground(s.schema(), w.d, l),
        s.schema().input_form.codec is Int,
        inputs_below(w.r),
        rows_right(w, l, s.requests()),
        w.r.step_graph.steps.len() <= n <= s.step_graph().steps.len(),
        settled(s, w, w2, l, v, n),
    ensures
        rows_right(w2, l, s.requests()),
{
    let (t, n0, cx) = (s.requests(), w.r.step_graph.steps.len(), w.sem.codecs);
    let (x0, x2) = (record_below(t, n0), record_below(t, n));
    s.lemma_lines();
    lemma_took(s, w, w2, l, v, n);
    reveal(rows_right);
    lemma_fed_at_input(w.r, l, x0);
    lemma_fed_at_input(w2.r, l, x2);
    assert(run_matches_log_inputs(w2.r, l, cx, x2)) by {
        reveal(run_matches_log_inputs);
        reveal(lines_in_form);
        reveal(same_inputs);
        assert forall|x: StepId| x.0 < x2.steps.len() implies {
            &&& #[trigger] takes_input_token(w2.r, l, x) == (line(x2.steps, x).token is Some)
            &&& line(x2.steps, x).token is Some ==> held_step_input(
                value_links(l),
                line(x2.steps, x),
            ).meaning(cx) == Some(w2.r.ingress[input_value(l, x)])
            &&& w2.r.engine_fed.contains(input_value(l, x)) == line(x2.steps, x).fed
        } by {
            let id = input_value(l, x);
            assert(line(x2.steps, x) == t.steps[x.0 as int]);
            assert(in_form(t.steps[x.0 as int], s.schema()));
            if x.0 < n0 {
                lemma_agrees_at(w.r, l, cx, x0, x);
                assert(line(x0.steps, x) == t.steps[x.0 as int]);
                assert(w.r.ingress.contains_key(id) == w2.r.ingress.contains_key(id));
            }
        }
    }
}

/// The run's steps, which are the first ones of the session, belong to registered requests, except
/// the load step.
proof fn lemma_first_asked(s: Lineage, d0: StepGraph, l: LinksV)
    requires
        s.inv(),
        schema_links(s.schema()) == step_graph_links(l),
        d0.steps.is_prefix_of(s.step_graph().steps),
    ensures
        steps_asked(first_lines(s.requests(), d0.steps.len()), d0, step_graph_links(l)),
        first_lines(s.requests(), d0.steps.len()).steps.len() == d0.steps.len(),
{
    s.lemma_lines();
    s.lemma_steps_asked();
    let t0 = first_lines(s.requests(), d0.steps.len());
    assert(t0.steps =~= s.requests().steps.subrange(0, t0.steps.len() as int));
    lemma_asked_first(s.requests(), s.step_graph(), t0, d0, step_graph_links(l));
}

/// **The rows stay right while the run took in the same**, whatever steps were linked since.
proof fn lemma_rows_stay(w: Served, w2: Served, l: LinksV, t: LineageLog, t2: LineageLog)
    requires
        rows_right(w, l, t),
        t2.steps.take(w.r.step_graph.steps.len() as int) == t.steps.take(
            w.r.step_graph.steps.len() as int,
        ),
        w2.sem == w.sem && w2.r.step_graph == w.r.step_graph && w2.r.ingress == w.r.ingress
            && w2.r.engine_fed == w.r.engine_fed,
    ensures
        rows_right(w2, l, t2),
{
    reveal(rows_right);
    let n = w.r.step_graph.steps.len();
    let (x, x2) = (record_below(t, n), record_below(t2, n));
    assert(x.steps == x2.steps);
    lemma_fed_at_input(w.r, l, x);
    lemma_fed_at_input(w2.r, l, x2);
    assert(run_matches_log_inputs(w2.r, l, w2.sem.codecs, x2)) by {
        reveal(run_matches_log_inputs);
        assert forall|y: StepId| y.0 < x2.steps.len() implies {
            &&& #[trigger] takes_input_token(w2.r, l, y) == (line(x2.steps, y).token is Some)
            &&& line(x2.steps, y).token is Some ==> held_step_input(
                value_links(l),
                line(x2.steps, y),
            ).meaning(w2.sem.codecs) == Some(w2.r.ingress[input_value(l, y)])
            &&& w2.r.engine_fed.contains(input_value(l, y)) == line(x2.steps, y).fed
        } by {
            lemma_agrees_at(w.r, l, w.sem.codecs, x, y);
        }
    }
}

/// **Everything else keeps `steps_right`**: more steps are linked, more requests are registered,
/// and the run continues with the same steps, inputs and table, whatever the devices did.
pub proof fn lemma_moved(
    s: Lineage,
    s2: Lineage,
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
)
    requires
        s.inv() && s2.inv(),
        steps_ground(s.schema(), w.d, l),
        steps_right(s, w, l, v),
        s.step_graph().steps.is_prefix_of(s2.step_graph().steps),
        s.requests().steps.is_prefix_of(s2.requests().steps),
        reqs_later(s.requests(), s2.requests()),
        w2.d == w.d && w2.sem == w.sem && w2.m == w.m,
        w2.r.step_graph == w.r.step_graph && w2.r.ingress == w.r.ingress && w2.r.engine_fed
            == w.r.engine_fed,
    ensures
        steps_right(s2, w2, l, v),
{
    let (t, t2, n) = (s.requests(), s2.requests(), w.r.step_graph.steps.len());
    reveal(steps_right);
    reveal(steps_ground);
    s.lemma_lines();
    coral_runtime_session_tables::lineage::lemma_prefix_trans(
        w.r.step_graph.steps,
        s.step_graph().steps,
        s2.step_graph().steps,
    );
    assert(t2.steps.take(n as int) =~= t.steps.take(n as int));
    assert(says_same(t, t2, n)) by {
        reveal(says_same);
        reveal(reqs_later);
    }
    assert(values_held(w2, l, record_below(t2, n))) by {
        reveal(values_held);
        assert(record_below(t2, n).steps == record_below(t, n).steps);
    }
    lemma_table_stays(w, w2, l, t, t2);
    lemma_rows_stay(w, w2, l, t, t2);
    lemma_first_asked(s, w.r.step_graph, l);
    assert(reqs_later(first_lines(t, n), first_lines(t2, n))) by {
        reveal(reqs_later);
    }
    lemma_leaves_later(w, w2, l, v, first_lines(t, n), first_lines(t2, n));
}

/// **What the session takes from `steps_right`**: the request table, the leaves and the rows are
/// right.
pub proof fn lemma_clauses<O: OpList, R: StepRule<O>>(s: Lineage, w: Served, rule: R)
    requires
        steps_right(s, w, R::links(rule.words()), leaf_value_rules::<O, R>(rule)),
    ensures
        table_right(w, R::links(rule.words()), s.requests()),
        leaves_right::<O, R>(w, rule, s.requests()),
        rows_right(w, R::links(rule.words()), s.requests()),
{
    reveal(steps_right);
    reveal(leaves_right);
}

/// **The run and the request table agree with the lines of the steps that ran**, so what is proved
/// of these lines holds for the run.
pub proof fn lemma_steps_agree(s: Lineage, w: Served, l: LinksV, v: LeafValueRules)
    requires
        steps_right(s, w, l, v),
    ensures
        map_agrees(w, l, first_lines(s.requests(), w.r.step_graph.steps.len())),
        run_matches_log_inputs(
            w.r,
            l,
            w.sem.codecs,
            first_lines(s.requests(), w.r.step_graph.steps.len()),
        ),
{
    let (x, t0) = (
        record_below(s.requests(), w.r.step_graph.steps.len()),
        first_lines(s.requests(), w.r.step_graph.steps.len()),
    );
    reveal(steps_right);
    reveal(table_right);
    reveal(rows_right);
    reveal(run_matches_log_inputs);
    assert(x.steps == t0.steps);
    assert forall|y: StepId| y.0 < t0.steps.len() implies {
        &&& #[trigger] takes_input_token(w.r, l, y) == (line(t0.steps, y).token is Some)
        &&& line(t0.steps, y).token is Some ==> held_step_input(
            value_links(l),
            line(t0.steps, y),
        ).meaning(w.sem.codecs) == Some(w.r.ingress[input_value(l, y)])
        &&& w.r.engine_fed.contains(input_value(l, y)) == line(t0.steps, y).fed
    } by {
        assert(takes_input_token(w.r, l, y) == (line(x.steps, y).token is Some));
    }
}

/// **What the claim takes of `steps_right`**, at any finished record `k`, with later records in
/// flight or failed half way: the requests of the cut run are placed right (`rule_requests_ok`,
/// which has `request_map_ok` and `leaves_ok`), in the run as it is read. `a` is where the steps of
/// the rule take a token on the device.
pub proof fn lemma_steps_serve<O: OpList, R: StepRule<O>>(
    s: Lineage,
    w: Served,
    pe: SemanticsEnv,
    rule: R,
    k: nat,
    a: TokenSources,
)
    requires
        s.inv(),
        steps_ground(s.schema(), w.d, R::links(rule.words())),
        steps_right(s, w, R::links(rule.words()), leaf_value_rules::<O, R>(rule)),
        rule_checked::<O, R>(w.d, pe, rule),
        reqs_aux_inputs_keyed(R::links(rule.words()), s.requests()),
        s.no_group_crosses(cut(w.r, k).step_graph.steps.len()),
        reads_tokens_so(s, w, R::links(rule.words()), k, a),
        R::links(rule.words()).feed is Some ==> unfed_depths(
            a,
            rule_place::<O, R>(rule),
            rule_request::<O, R>(rule),
        ),
    ensures
        rule_requests_ok(seen_of(cut_served(w, k), a), rule),
{
    let (l, v, n) = (
        R::links(rule.words()),
        leaf_value_rules::<O, R>(rule),
        w.r.step_graph.steps.len(),
    );
    reveal(steps_right);
    reveal(steps_ground);
    s.lemma_lines();
    lemma_steps_agree(s, w, l, v);
    lemma_first_asked(s, w.r.step_graph, l);
    assert(leaves_ok(w, l, v.place, v.request)) by {
        reveal(leaf_ground);
        lemma_leaves_ok(w, l, v, first_lines(s.requests(), n));
    }
    assert(forall|q: ReqId| #[trigger]
        w.m.contains_key(q) ==> s.requests().reqs[q].last is Some && (
        s.requests().reqs[q].last->0).0 < n) by {
        reveal(table_right);
    }
    lemma_read_requests::<O, R>(s, pe, w, rule, k, a);
}

/// **Every other leaf that the run took in has its length** (`other_leaves_fit`), from the same.
pub proof fn lemma_steps_leaves<O: OpList, R: StepRule<O>>(
    s: Lineage,
    w: Served,
    pe: SemanticsEnv,
    rule: R,
    token_shape: Seq<nat>,
)
    requires
        s.inv(),
        steps_ground(s.schema(), w.d, R::links(rule.words())),
        steps_right(s, w, R::links(rule.words()), leaf_value_rules::<O, R>(rule)),
        rule_checked::<O, R>(w.d, pe, rule),
        leaves_fit(w.d, R::links(rule.words()), leaf_shapes::<O, R>(rule, token_shape)),
        askers_admitted::<O, R>(rule, s.requests()),
    ensures
        other_leaves_fit(w.d, w.r, R::links(rule.words())),
{
    let l = R::links(rule.words());
    let t0 = first_lines(s.requests(), w.r.step_graph.steps.len());
    reveal(steps_right);
    reveal(steps_ground);
    s.lemma_lines();
    lemma_first_asked(s, w.r.step_graph, l);
    assert(askers_admitted::<O, R>(rule, t0)) by {
        reveal(askers_admitted);
    }
    assert(values_held(w, l, t0)) by {
        reveal(values_held);
    }
    lemma_other_leaves_fit::<O, R>(w, rule, t0, token_shape);
}

// ---------------------------------------------------------------- The session
/// **The links fit the deployment** (`leaf_ground`), from verified startup.
/// `VerifiedStartup::facts` ensures both premises.
pub proof fn lemma_leaf_ground<O: OpList, R: StepRule<O>>(d: Deployment, pe: SemanticsEnv, rule: R)
    requires
        rule_checked::<O, R>(d, pe, rule),
        verified(d, pe),
    ensures
        leaf_ground(d, R::links(rule.words())),
{
    reveal(rule_checked);
    reveal(leaf_ground);
}

} // verus!
