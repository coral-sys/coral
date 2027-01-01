//! **The names of the records after a submission**: `lemma_submit_names`, as `steps::submit` states
//! it. Each record is looked at alone (`named_at`): an older one keeps its names on the longer step
//! graph, a record of the block table names the load step alone, and the token record is named as
//! the batch that its block was checked for.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::every_plan::{plan_serves, plans_serve};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kinds_opened_to, names_recorded, batched_requests_end_right, batched_requests_all_give,
    batched_requests_rows_served, lemma_rows_served_lines, lemma_counted_from, lemma_ends_lines,
    lemma_kinds_lines, lemma_all_give_lines, lemma_recorded_from, lemma_recorded_lines, named_run,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::{rows_fit, rows_served};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::kept_for;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_before::{keeps_at, lemma_kept_same};
#[cfg(verus_keep_ghost)]
use super::super::last_picks::lemma_kept_over;
#[cfg(verus_keep_ghost)]
use super::kept_outputs::lemma_update_keeps_none;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::{ends_staged, lemma_ends_later, lemma_rows_later};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    counted, lemma_load_names_are, lemma_named_lines, lemma_batched_requests_lines,
    lemma_runs_no_step, load_names, named_as, batched_requests_in_step_graph,
    batched_requests_of_kind, rows_run,
    edges::session_edges,
    step_across::{backs_named, kind_backs_named, lemma_backs_stay, lemma_names_over},
};
use coral_runtime_execution::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{lemma_opened_keys, opened_ok, plan_ok};
use coral_runtime_execution::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::params_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_checked, lemma_later_parts, lemma_no_steps, lemma_submit_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::lemma_ran;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::record_check::CheckedBlock;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    block_checked, tokens_are_outputs, steps_all_give,
};
use coral_runtime_table_checks::staged_facts::record_group::CheckedStep;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{in_ranges, judged_for, step_checked};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::{rows_counted, ParamNames};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_linked_in_turn, linked_in_turn};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::run_extends;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::frame_names;
use coral_spec::execution::memory::ParamId;
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
#[cfg(verus_keep_ghost)]
use super::readouts_noted::lemma_token_older_apart;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::submit::{
    copy::{copy_gives, lemma_copy_listed},
    pass::lemma_pass_listed,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One record
/// **What the names say of record `q`**: `names_right` for that one record.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn named_at<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
) -> bool {
    let (sub, kind) = (h.lists.2[q], h.kinds[q]);
    &&& named_as(sub, q, kind, kept_for(h, q)) && batched_requests_in_step_graph(
        r.step_graph,
        h.steps.schema(),
        kind,
    )
    &&& counted((named_run(h).param_names)(sub.plan), sub.args.ints, kind)
    &&& kind_backs_named(kind, sub, r.step_graph, h.steps.schema())
    &&& record_kind(kind) == h.opened.0.spec_plans()[sub.plan as int].spec_plan_invocation_kind()
    &&& ends_staged(r.step_graph, h.links, kind) && rows_run(kind)
    &&& rows_fit(h.opened.1.keys.plans@[sub.plan as int].stages@, h.links, kind)
    &&& kind matches SubmittedAs::Tokens(bt) ==> rows_served(
        h.opened.1.keys.plans@[sub.plan as int].stages@,
        r.step_graph,
        bt,
    )
}

/// `names_right` gives `named_at` for each record that it speaks of.
pub(in crate::execution_state) proof fn lemma_names_read<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    w: Served,
    next: nat,
    q: int,
)
    requires
        names_right(h, w, next),
        0 <= q < next && q < h.lists.2.len(),
    ensures
        named_at(h, w.r, q),
        h.kinds.len() == h.lists.2.len() && h.kinds[0] is Load,
{
    reveal(names_right);
    reveal(named_at);
    let k = q as nat;
    assert(names_recorded(h, w.r, k));
    lemma_recorded_lines(h, w.r, k);
    lemma_kinds_lines(h, k);
    lemma_ends_lines(h, w.r, k);
    lemma_all_give_lines(h, k);
    lemma_rows_served_lines(h, w.r, k);
    assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
    assert(ends_staged(w.r.step_graph, h.links, h.kinds[q]));
}

/// The records up to `k`, each named (`named_at`), give the five lines of `names_right` for `k`,
/// one line at a time.
proof fn lemma_names_to<'a, B: Backend, K: HostKernel<B>>(h: SessionParts<'a, B, K>, r: Run, k: nat)
    requires
        h.kinds.len() == h.lists.2.len() && h.kinds.len() > 0 && h.kinds[0] is Load,
        forall|q: int| 0 <= q <= k && q < h.lists.2.len() ==> #[trigger] named_at(h, r, q),
    ensures
        names_recorded(h, r, k) && kinds_opened_to(h, k) && batched_requests_end_right(h, r, k)
            && batched_requests_all_give(h, k) && batched_requests_rows_served(h, r, k),
{
    assert(names_recorded(h, r, k)) by {
        // Each part is a trigger, as in `lemma_names_made`.
        assert forall|q: int|
            #![trigger named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q))]
            #![trigger batched_requests_in_step_graph(r.step_graph, h.steps.schema(), h.kinds[q])]
            #![trigger counted((named_run(h).param_names)(h.lists.2[q].plan), h.lists.2[q].args.ints, h.kinds[q])]
            0 <= q <= k && q < h.lists.2.len() implies {
            &&& named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q))
            &&& batched_requests_in_step_graph(r.step_graph, h.steps.schema(), h.kinds[q])
            &&& counted(
                (named_run(h).param_names)(h.lists.2[q].plan),
                h.lists.2[q].args.ints,
                h.kinds[q],
            )
            &&& kind_backs_named(h.kinds[q], h.lists.2[q], r.step_graph, h.steps.schema())
        } by {
            assert(named_at(h, r, q));
            reveal(named_at);
        }
        lemma_recorded_from(h, r, k);
    }
    assert(kinds_opened_to(h, k)) by {
        lemma_kinds_lines(h, k);
        assert forall|q: int| 0 <= q <= k && q < h.lists.2.len() implies record_kind(
            #[trigger] h.kinds[q],
        ) == h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind() by {
            assert(named_at(h, r, q));
            reveal(named_at);
        }
    }
    assert(batched_requests_end_right(h, r, k)) by {
        lemma_ends_lines(h, r, k);
        assert forall|q: int| 0 <= q <= k && q < h.lists.2.len() implies ends_staged(
            r.step_graph,
            h.links,
            #[trigger] h.kinds[q],
        ) && rows_run(h.kinds[q]) by {
            assert(named_at(h, r, q));
            reveal(named_at);
        }
    }
    assert(batched_requests_all_give(h, k)) by {
        lemma_all_give_lines(h, k);
        assert forall|q: int| 0 <= q <= k && q < h.lists.2.len() implies rows_fit(
            h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
            h.links,
            #[trigger] h.kinds[q],
        ) by {
            assert(named_at(h, r, q));
            reveal(named_at);
        }
    }
    assert(batched_requests_rows_served(h, r, k)) by {
        lemma_rows_served_lines(h, r, k);
        assert forall|q: int| 0 <= q <= k && q < h.lists.2.len() implies (
        #[trigger] h.kinds[q] matches SubmittedAs::Tokens(bt) ==> rows_served(
            h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
            r.step_graph,
            bt,
        )) by {
            assert(named_at(h, r, q));
            reveal(named_at);
        }
    }
}

/// `named_at` for each record gives `names_right`.
pub(in crate::execution_state) proof fn lemma_names_made<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    w: Served,
    next: nat,
)
    requires
        h.kinds.len() == h.lists.2.len() && h.kinds.len() > 0 && h.kinds[0] is Load,
        forall|q: int| 0 <= q < next && q < h.lists.2.len() ==> #[trigger] named_at(h, w.r, q),
    ensures
        names_right(h, w, next),
{
    // Each part of the statement is a trigger: the solver chooses which one it looks at first, and
    // only the first is one in `names_right`.
    assert forall|k: nat|
        #![trigger names_recorded(h, w.r, k)]
        #![trigger kinds_opened_to(h, k)]
        #![trigger batched_requests_end_right(h, w.r, k)]
        #![trigger batched_requests_all_give(h, k)]
        #![trigger batched_requests_rows_served(h, w.r, k)]
        k < next implies names_recorded(h, w.r, k) && kinds_opened_to(h, k)
        && batched_requests_end_right(h, w.r, k) && batched_requests_all_give(h, k)
        && batched_requests_rows_served(h, w.r, k) by {
        lemma_names_to(h, w.r, k);
    }
    assert(names_right(h, w, next)) by {
        reveal(names_right);
    }
}

/// **An older record stays named**: its entry and its kind are the old ones, and its steps are read
/// on a step graph that extends the old one.
pub(in crate::execution_state) proof fn lemma_named_kept<'a, B: Backend, K: HostKernel<B>>(
    a: SessionParts<'a, B, K>,
    b: SessionParts<'a, B, K>,
    ra: Run,
    rb: Run,
    q: int,
)
    requires
        named_at(a, ra, q),
        b.lists.2[q] == a.lists.2[q] && b.kinds[q] == a.kinds[q],
        b.opened == a.opened && b.links == a.links && b.steps.schema() == a.steps.schema(),
        ra.step_graph.steps.is_prefix_of(rb.step_graph.steps),
        // The records before it are the old ones too.
        kept_for(b, q) == kept_for(a, q),
    ensures
        named_at(b, rb, q),
{
    reveal(named_at);
    lemma_ends_later(ra.step_graph, rb.step_graph, a.links, a.kinds[q]);
    lemma_rows_later(ra.step_graph, rb.step_graph, a.steps.schema(), a.links, a.kinds[q]);
    if let SubmittedAs::Tokens(bt) = a.kinds[q] {
        let (sub, e) = (a.lists.2[q], session_edges(a.steps.schema()).back);
        lemma_backs_stay(sub.names, ra.step_graph, rb.step_graph, e, sub.steps);
        let p = a.opened.1.keys.plans@[a.lists.2[q].plan as int].stages@;
        assert(rows_served(p, rb.step_graph, bt)) by {
            assert(rows_served(p, ra.step_graph, bt));
            reveal(rows_served);
            assert forall|i: int| 0 <= i < ra.step_graph.steps.len() implies ra.step_graph.steps[i]
                == rb.step_graph.steps[i] by {}
        }
    }
}

/// **A record of the block table is named**: it runs no step, names the load step alone, and is of
/// an update plan. The same holds of a pass, of a plan that only proposes.
proof fn lemma_named_update<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
)
    requires
        h.kinds[q] is Update
            && h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind() is Update
            || h.kinds[q] is Proposes
            && h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind() is Proposes,
        h.lists.2[q].steps == Seq::<StepId>::empty() && h.lists.2[q].names == load_names(),
    ensures
        named_at(h, r, q),
{
    reveal(named_at);
    reveal(ends_staged);
    reveal(rows_run);
    lemma_named_lines(h.lists.2[q], q, h.kinds[q], kept_for(h, q));
    lemma_batched_requests_lines(r.step_graph, h.steps.schema(), h.kinds[q]);
}

// ---------------------------------------------------------------- The token record
/// What verified startup found of plan `p`: which parameter is which count, and that its stages
/// serve what its records name.
pub(in crate::execution_state) proof fn lemma_plan_known<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len(),
    ensures
        params_opened(
            c.raw.plans@[p],
            c.keys.parts,
            o.spec_plans()[p].spec_table_places(),
            o.spec_plans()[p].spec_plan_invocation_kind(),
            o.spec_plans()[p].spec_params(),
        ),
        plan_serves(o.spec_plans(), c.keys, c.leaves.0, p),
        c.raw.den() == c.deployment,
{
    lemma_opened_keys::<B, K>(o, c, k);
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
    reveal(plans_serve);
}

/// The kind that a record checked for `g` is noted as.
spec fn kind_of_rows(g: CheckedStep, kind: SubmittedAs) -> bool {
    match *g.keys {
        InvocationKeys::Tokens(b) => kind == SubmittedAs::Tokens(*b),
        InvocationKeys::Last(e) => kind == (SubmittedAs::OneRequest {
            last_step: e.den(),
            buffer_part: g.buffer_part,
        }),
    }
}

/// **The arguments that a block was judged under give the counts of its batch**, and there is no
/// parameter past the plan's last one. The buffer part is not a count, and nothing compares it
/// here.
proof fn lemma_judged_counts(c: CheckedBlock, g: CheckedStep, kind: SubmittedAs)
    requires
        judged_for(c, g),
        kind_of_rows(g, kind),
    ensures
        counted(
            ParamNames { buffer_part: u64::MAX, ..g.params.names },
            ints_den(c.made().params),
            kind,
        ),
        !ints_den(c.made().params).contains_key(ParamId(u64::MAX as nat)),
{
    reveal(judged_for);
    reveal(rows_counted);
    reveal(in_ranges);
    assert(vstd::slice::spec_slice_len(g.ranges) == g.ranges@.len());
}

/// **Where a plan hands every batch token to the host, each step of a batched request gives an
/// output**: the record check asked it.
proof fn lemma_judged_single(c: CheckedBlock, g: CheckedStep, b: Batch)
    requires
        judged_for(c, g),
        block_checked(c.block(), c.made()),
        c.made().batch == Some(b),
        g.places.every_step,
    ensures
        steps_all_give(b),
{
    reveal(judged_for);
    reveal(block_checked);
    reveal(tokens_are_outputs);
}

/// The token record's steps are all different, since their numbers are consecutive.
proof fn lemma_between_apart(n0: nat, n1: nat)
    ensures
        steps_between(n0, n1).no_duplicates(),
{
}

/// **The token record has the names of its batch, and runs its steps.**
proof fn lemma_token_named<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    sub: SubmittedInvocation,
    q: int,
)
    requires
        t.turned(),
        submitted(t, s),
        sent_record(t, s),
        sub.steps == s.at.steps@.steps && sub.names == s.at.steps@.names,
    ensures
        named_as(sub, q, s.kind, t.old.kept_now()),
{
    reveal(sent_record);
    lemma_names_over(
        s.kind,
        s.g.keys.names(),
        across_told(t.old.handle.steps(), s.links, s.g.keys.steps().len()),
        t.old.kept_now(),
    );
    lemma_named_lines(sub, q, s.kind, t.old.kept_now());
    lemma_token_older_apart(t, s);
    lemma_between_apart(
        t.old.handle.steps().step_graph().steps.len(),
        s.linked.steps().step_graph().steps.len(),
    );
}

/// **The token record's plan counts its batch by the keys' parameters, is of its kind, and takes
/// its batch.**
proof fn lemma_token_planned<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        sent_record(t, s),
        opened_ok::<B, K>(
            t.old.path.view().opened.0,
            t.old.path.view().opened.1,
            t.old.path.view().host.0,
        ),
        t.old.path.view().opened.1.leaves.0 == t.links(),
        s.at.plan < t.old.path.view().opened.0.spec_plans().len(),
    ensures
        ({
            let (h, plan) = (t.old.session(), s.at.plan as int);
            &&& counted(
                (named_run(h).param_names)(plan as nat),
                ints_den(s.c.record().made().params),
                s.kind,
            )
            &&& record_kind(s.kind) == h.opened.0.spec_plans()[plan].spec_plan_invocation_kind()
            &&& rows_fit(h.opened.1.keys.plans@[plan].stages@, h.links, s.kind)
        }),
{
    let (h, plan, p) = (t.old.session(), s.at.plan as int, t.old.path.view());
    reveal(sent_record);
    lemma_plan_known::<B, K>(p.opened.0, p.opened.1, p.host.0, plan);
    lemma_build_checked((p, p), (s.tables.0, s.tables.0), s.g, s.c);
    lemma_judged_counts(s.c.record(), s.g, s.kind);
    assert(counted(
        (named_run(h).param_names)(plan as nat),
        ints_den(s.c.record().made().params),
        s.kind,
    )) by {
        reveal(params_opened);
        lemma_counted_from(
            h,
            plan as nat,
            ParamNames { buffer_part: u64::MAX, ..s.g.params.names },
            ints_den(s.c.record().made().params),
            s.kind,
        );
    }
    if let SubmittedAs::Tokens(b) = s.kind {
        if s.g.places.every_step {
            assert(block_checked(s.c.record().block(), s.c.record().made())) by {
                reveal(step_checked);
            }
            lemma_judged_single(s.c.record(), s.g, b);
        }
    }
}

// ---------------------------------------------------------------- The lists
/// **The session before**, which had not stopped: each record on the list was submitted whole and
/// has a kind, and every linked step ran.
proof fn lemma_names_before<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        t.old.fault is None,
    ensures
        ({
            let (p, n) = (t.old.path.view(), t.old.path.view().lists.2.len());
            &&& path_state(p, t.old.path.startup().served().d())
            &&& p.next == n && n >= 1 && t.old.kinds@.len() == n
            &&& t.old.ran() == t.old.handle.steps().step_graph().steps.len()
        }),
{
    let p = t.old.path.view();
    reveal(ExecutionState::state_holds);
    assert(p.sides.live() && p.next >= 1) by {
        reveal(numbers_right);
    }
    assert(p.lists.0.len() == p.lists.2.len() && t.old.kinds@.len() == p.lists.2.len()) by {
        reveal(written_right);
    }
    assert(p.next == p.lists.0.len()) by {
        lemma_state(p, t.old.path.startup().served().d());
    }
    reveal(caught_up);
}

/// **The records and their kinds after the call**, one entry each: the older ones stay, then come
/// those of the block table, then the token record. Only an `Ok` counts the token record as
/// submitted whole.
proof fn lemma_names_listed<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        ({
            let (a, b, p1) = (t.old.session(), t.new.session(), t.new.path.view());
            let (n, u) = (a.lists.2.len(), s.updates());
            &&& a.lists.2.is_prefix_of(b.lists.2) && a.kinds.is_prefix_of(b.kinds)
            &&& b.kinds.len() == b.lists.2.len() && n >= 1 && p1.next <= n + u + 1
                && b.lists.2.len() <= n + u + 1
            &&& forall|q: int|
                n <= q < b.kinds.len() && q < n + u ==> (#[trigger] b.kinds[q]) is Update
            &&& b.kinds.len() == n + u + 1 ==> b.kinds[(n + u) as int] == s.kind
            &&& p1.next > n + u ==> b.lists.2.len() == n + u + 1
        }),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (n, u) = (p0.lists.2.len(), s.updates());
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    lemma_names_before(t);
    assert(p0.lists.2.is_prefix_of(p1.lists.2) && p1.lists.2.len() <= n + u + 1 && p1.next <= n + u
        + 1 && (p1.next > n + u ==> p1.lists.2.len() == n + u + 1)) by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    }
    reveal(sent_ghosts);
}

/// **What the names read beside the records**: verified startup, the links and the graph stay, and
/// the run's steps grow; once the token record is on the list, whole or not, the run has every step
/// that is linked.
proof fn lemma_names_ground<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
    ensures
        ({
            let (a, b) = (t.old.session(), t.new.session());
            &&& b.opened == a.opened && b.links == a.links && b.steps.schema() == a.steps.schema()
                && b.steps == s.linked.steps()
            &&& t.w.r.step_graph.steps.is_prefix_of(t.w2.r.step_graph.steps)
            &&& t.new.path.view().lists.2.len() > a.lists.2.len() + s.updates()
                ==> t.w2.r.step_graph == s.linked.steps().step_graph()
        }),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (a, b, u) = (t.old.handle.steps(), s.linked.steps(), s.updates());
    assert(t.old.fault is None && t.new.handle.steps() == b && linked_in_turn(
        a,
        s.links,
        b,
        s.tokens,
    )) by {
        reveal(sent_links);
    }
    lemma_names_before(t);
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    assert(t.w.r.step_graph.steps.is_prefix_of(t.w2.r.step_graph.steps)) by {
        reveal(run_later);
        reveal(run_extends);
    }
    assert(t.new.path.startup() == t.old.path.startup() && p1.opened == p0.opened && (
    p1.lists.2.len() > p0.lists.2.len() + u ==> t.new.ran() == t.old.ran()
        + s.at.steps@.steps.len())) by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
        lemma_later_parts(p0, p1);
        lemma_ran(p0.lists.2, p1.lists.2, u, s.at.steps@.steps);
    }
    if p1.lists.2.len() > p0.lists.2.len() + u {
        assert(s.at.steps@.steps.len() == b.step_graph().steps.len() - a.step_graph().steps.len())
            by {
            reveal(sent_record);
        }
        assert(t.w2.r.step_graph.steps =~= b.step_graph().steps && t.w2.r.step_graph.group
            == b.step_graph().group) by {
            reveal(ExecutionState::is_run);
        }
    }
}

/// **The kept outputs of a record on the list**: an older record's are the old ones, and a new
/// one's are those that the GPU held before the call, since a record of the block table writes
/// none.
pub(super) proof fn lemma_kept_listed<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, q: int)
    requires
        t.before(),
        submitted(t, s),
        0 <= q < t.new.session().lists.2.len() && q <= t.old.session().lists.2.len() + s.updates(),
    ensures
        q < t.old.session().lists.2.len() ==> kept_for(t.new.session(), q) == kept_for(
            t.old.session(),
            q,
        ),
        q >= t.old.session().lists.2.len() ==> kept_for(t.new.session(), q) == t.old.kept_now(),
{
    let (a, b, p0, p1) = (t.old.session(), t.new.session(), t.old.path.view(), t.new.path.view());
    let (n, u, plans, d) = (
        a.lists.2.len() as int,
        s.updates() as int,
        p0.opened.0.spec_plans(),
        t.old.path.startup().served().d(),
    );
    let (wa, wb) = (keeps_at(a.lists.2, plans), keeps_at(b.lists.2, plans));
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    lemma_names_before(t);
    lemma_names_listed(t, s);
    lemma_state(p0, d);
    reveal(sent_path);
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_later_parts(p0, p1);
    assert forall|j: int| #![trigger a.kinds[j]] #![trigger wa(j)] 0 <= j < n implies a.kinds[j]
        == b.kinds[j] && wa(j) == wb(j) by {
        assert(a.kinds[j] == b.kinds.subrange(0, n)[j] && a.lists.2[j] == b.lists.2.subrange(
            0,
            n,
        )[j]);
    }
    if q < n {
        lemma_kept_same((a.kinds, wa), (b.kinds, wb), q);
    } else {
        lemma_kept_same((a.kinds, wa), (b.kinds, wb), n);
        assert forall|j: int| n <= j < q implies !#[trigger] wb(j) by {
            lemma_update_keeps_none::<B, K>(
                p0.opened.0,
                p0.opened.1,
                p0.host.0,
                b.lists.2[j].plan as int,
            );
        }
        lemma_kept_over(b.kinds, wb, n, q);
    }
}

/// **A record that the submission put on the list is named**: one of the block table, or the token
/// record.
proof fn lemma_names_new<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, q: int)
    requires
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
        batched_requests_in_step_graph(
            s.linked.steps().step_graph(),
            s.linked.steps().schema(),
            s.kind,
        ),
        ends_staged(s.linked.steps().step_graph(), t.links(), s.kind) && rows_run(s.kind),
        kind_served(t, s),
        s.kind is Tokens ==> backs_named(
            s.at.steps@.names,
            s.linked.steps().step_graph(),
            session_edges(s.linked.steps().schema()).back,
            s.at.steps@.steps,
        ),
        t.old.session().lists.2.len() <= q < t.new.session().lists.2.len(),
    ensures
        named_at(t.new.session(), t.w2.r, q),
{
    let (a, b, p0, p1) = (t.old.session(), t.new.session(), t.old.path.view(), t.new.path.view());
    let d = t.old.path.startup().served().d();
    let (n, u) = (a.lists.2.len(), s.updates());
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    lemma_names_before(t);
    lemma_names_listed(t, s);
    lemma_names_ground(t, s);
    lemma_state(p0, d);
    reveal(sent_path);
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    if q < n + u {
        assert(b.kinds[q] is Update);
        assert(p1.lists.2[q] == b.lists.2[q]);
        lemma_no_steps();
        assert(b.lists.2[q].names == frame_names(Seq::empty(), StepId(0)));
        lemma_load_names_are();
        lemma_named_update(b, t.w2.r, q);
    } else {
        t.old.path.lemma_view_opened();
        assert(s.at.plan < p0.opened.0.spec_plans().len()) by {
            lemma_state(p1, d);
            lemma_opened_keys::<B, K>(p0.opened.0, p0.opened.1, p0.host.0);
            reveal(plans_run);
            assert(p1.lists.2[q].plan == s.at.plan);
        }
        lemma_kept_listed(t, s, q);
        lemma_token_named(t, s, b.lists.2[q], q);
        lemma_token_planned(t, s);
        reveal(kind_served);
        reveal(named_at);
    }
}

/// **The new records are named as their batches are**; the old names are read on a longer step
/// graph (`lemma_ends_later`).
pub(in crate::execution_state) proof fn lemma_submit_names<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        batched_requests_in_step_graph(
            s.linked.steps().step_graph(),
            s.linked.steps().schema(),
            s.kind,
        ),
        ends_staged(s.linked.steps().step_graph(), t.links(), s.kind) && rows_run(s.kind),
        kind_served(t, s),
        s.kind is Tokens ==> backs_named(
            s.at.steps@.names,
            s.linked.steps().step_graph(),
            session_edges(s.linked.steps().schema()).back,
            s.at.steps@.steps,
        ),
    ensures
        names_right(t.new.session(), t.w2, t.new.path.view().lists.2.len()),
{
    let (a, b, p0, p1) = (t.old.session(), t.new.session(), t.old.path.view(), t.new.path.view());
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    lemma_names_before(t);
    lemma_names_listed(t, s);
    lemma_names_ground(t, s);
    assert(names_right(a, t.w, p0.lists.2.len())) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_names_read(a, t.w, p0.lists.2.len(), 0);
    assert forall|q: int| 0 <= q < b.lists.2.len() implies #[trigger] named_at(b, t.w2.r, q) by {
        if q < a.lists.2.len() {
            lemma_names_read(a, t.w, p0.lists.2.len(), q);
            lemma_kept_listed(t, s, q);
            lemma_named_kept(a, b, t.w.r, t.w2.r, q);
        } else {
            lemma_names_new(t, s, q);
        }
    }
    lemma_names_made(b, t.w2, p1.lists.2.len());
}

// ---------------------------------------------------------------- A pass
/// **A record that copies is named**: by the request's one batched request, which runs no step, as
/// it was known before it was submitted (`copy_named`).
proof fn lemma_named_copy<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, c: CopyOf, q: int)
    requires
        t.before() && passed_out(t, s) && pass_listed(t) && s.copy == Some(c),
        q == t.old.path.view().lists.2.len() && t.w2.r.step_graph
            == t.old.handle.steps().step_graph(),
    ensures
        named_at(t.new.session(), t.w2.r, q),
{
    let (h, p0, p1, d) = (
        t.new.session(),
        t.old.path.view(),
        t.new.path.view(),
        t.old.path.startup().served().d(),
    );
    let kind = SubmittedAs::Copies(c.batch);
    lemma_passed(t, s);
    assert(h.kinds[q] == kind && h.links == t.old.links()) by {
        reveal(passed_out);
    }
    assert(copy_named(t.old, c) && copy_gives(
        (p0, p1),
        s.tables,
        (s.plan as int, c.ints, c.steps()),
        s.r,
    ) && p0.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Copies) by {
        reveal(passed_out);
        reveal(pass_sent);
        reveal(copy_ready);
        reveal(restore_submitted_right);
    }
    lemma_copy_listed((p0, p1), s.tables, (s.plan as int, c.ints, c.steps()), s.r, d);
    let sub = h.lists.2[q];
    assert(sub.names == c.steps().names && sub.steps == Seq::<StepId>::empty() && sub.args.ints
        == ints_den(c.ints) && sub.plan == s.plan);
    assert(batched_requests_of_kind(kind).steps() =~= Seq::<StepId>::empty()) by {
        reveal(copy_named);
        lemma_runs_no_step(c.batch);
    }
    lemma_named_lines(sub, q, kind, kept_for(h, q));
    assert(counted((named_run(h).param_names)(sub.plan), sub.args.ints, kind)) by {
        reveal(copy_named);
        assert(named_run(h).param_names == named_run(t.old.session()).param_names);
        assert(counted((named_run(t.old.session()).param_names)(sub.plan), ints_den(c.ints), kind));
    }
    reveal(copy_named);
    reveal(named_at);
    reveal(rows_run);
}

/// **A pass is named as a record that runs no step**, and the older names stay.
pub(in crate::execution_state) proof fn lemma_passed_names<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        names_right(t.new.session(), t.w2, t.new.path.view().lists.2.len()),
{
    let (a, b, p0, p1, d) = (
        t.old.session(),
        t.new.session(),
        t.old.path.view(),
        t.new.path.view(),
        t.old.path.startup().served().d(),
    );
    let n = p0.lists.2.len() as int;
    lemma_passed(t, s);
    assert(t.w.r.step_graph.steps.is_prefix_of(t.w2.r.step_graph.steps)) by {
        reveal(run_later);
        reveal(run_extends);
    }
    assert(names_right(a, t.w, p0.lists.2.len())) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_names_read(a, t.w, p0.lists.2.len(), 0);
    reveal(passed_out);
    let (wa, wb) = (
        keeps_at(a.lists.2, p0.opened.0.spec_plans()),
        keeps_at(b.lists.2, p0.opened.0.spec_plans()),
    );
    assert forall|j: int|
        #![trigger b.kinds[j]]
        #![trigger b.lists.2[j]]
        0 <= j < n implies b.kinds[j] == a.kinds[j] && b.lists.2[j] == a.lists.2[j] by {
        assert(a.lists.2[j] == b.lists.2.subrange(0, n)[j]);
    }
    assert forall|q: int| 0 <= q < b.lists.2.len() implies #[trigger] named_at(b, t.w2.r, q) by {
        if q < n {
            lemma_names_read(a, t.w, p0.lists.2.len(), q);
            lemma_kept_same((a.kinds, wa), (b.kinds, wb), q);
            lemma_named_kept(a, b, t.w.r, t.w2.r, q);
        } else {
            reveal(pass_sent);
            if let Some(c) = s.copy {
                assert(t.w2.r.step_graph.steps =~= t.old.handle.steps().step_graph().steps
                    && t.w2.r.step_graph.group == t.old.handle.steps().step_graph().group) by {
                    reveal(ExecutionState::is_run);
                }
                lemma_named_copy(t, s, c, q);
            } else {
                lemma_pass_listed(
                    (p0, p1),
                    s.tables,
                    (s.plan as int, s.made.params, (s.made.plan.places.parts@, s.block)),
                    s.r,
                    d,
                );
                lemma_no_steps();
                lemma_load_names_are();
                lemma_named_update(b, t.w2.r, q);
            }
        }
    }
    lemma_names_made(b, t.w2, p1.lists.2.len());
}

} // verus!
