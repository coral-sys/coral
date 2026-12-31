//! **What the records of a session are, read back from its clauses**, for a proof in another crate:
//! the kind and the plan of each, the steps that it runs, what it names, and what its integers
//! count (`lemma_read_kind`, `lemma_read_steps`). This file goes from the whole
//! (`ExecutionParts::holds`) to the lines, not from the lines to a clause. As long as nothing
//! stopped the session every record was submitted whole, so this is said of all of them.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::stitched::lemma_stitched_turns;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kept_for, kinds_opened_to, lemma_kinds_lines, lemma_all_give_lines, lemma_recorded_lines,
    named_run, names_recorded, batched_requests_end_right, batched_requests_all_give,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::plan_takes::opened_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::{rows_fit, serves_at};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    counted, lemma_named_lines, load_names, named_as, batched_requests_of_kind,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{keys_opened, opened_ok, plan_ok, OpenCtx};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::{kinds_opened, OpenedPlans};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_args;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_records_args;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::outputs_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{lemma_records_are, records_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{lemma_steps_are, steps_in_turn};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_ran;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    previous_steps::carries_chain,
    step_across::{batch_over, lemma_names_by_chain},
    with_kept,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::frame_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_input_edge, lemma_step_graph_links, schema_links};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::batch_steps;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::{last_step_names, InvocationBatch};
use coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::steps_all_give;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::{param_is, rows_counted};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::output_count_before;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::Use;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_plans::key_forms_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::request_plans::by_request;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, invocation_args_ok};
use coral_spec::model::graph::{StageId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::step_graph_wf;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;

verus! {

/// **What the integers and the names of a batch record `b` say**, on a deployment whose plans' keys
/// count with `n`. The record runs the steps of its batched requests. It names what they name, the
/// outputs that the GPU holds when it starts (those of the steps `prev`), and the values that the
/// units hold then. Its integers count its batch tokens and the batch tokens that give an output.
// verus-lint: allow(no-new-open-spec): what a proof in another crate reads of a record of token rows
pub open spec fn token_record_contents(
    s: SubmittedInvocation,
    n: coral_plan_units::key_forms::KeyParts,
    b: Batch,
    prev: Seq<StepId>,
) -> bool {
    &&& b.wf() && s.steps == batch_steps(b.den(), b.den().len() as int)
    &&& batch_over(s.names, b, frame_names(b.den(), StepId(0)), prev)
    &&& param_is(s.args.ints, n.token_count_param, s.steps.len() as int) && param_is(
        s.args.ints,
        n.picks,
        output_count_before(b, b.requests@.len() as int),
    )
}

/// Record `s` runs, names and counts what the steps `r` of one request do: its input, and one step
/// after it if there is one. The names are `r`'s with the load step beside them. The counts are in
/// the parameters that the plans' keys count with. The buffer part has none there;
/// `ExecutionParts::lemma_last_block_read` has it. Opaque: a reader reveals it.
// verus-lint: allow(no-new-open-spec): what a proof in another crate reads of a record of one request
#[verifier::opaque]
pub open spec fn request_record_contents(
    s: SubmittedInvocation,
    n: coral_plan_units::key_forms::KeyParts,
    r: OneRequestInvocation,
) -> bool {
    &&& r.wf(StepId(0)) && s.steps == r.steps() && s.names == last_step_names(r, StepId(0))
    &&& r.last is Some ==> param_is(s.args.ints, n.token_count_param, 1)
    &&& param_is(s.args.ints, n.past.count, r.input.len() as int)
    &&& param_is(
        s.args.ints,
        n.back.count,
        if r.back is Some {
            1
        } else {
            0
        },
    )
}

/// What the names' clauses say of record `q`, a record of one request.
proof fn lemma_last_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
    last_step: OneRequestInvocation,
    buffer_part: u32,
)
    requires
        0 <= q < h.lists.2.len(),
        names_recorded(h, r, q as nat),
        h.kinds[q] == (SubmittedAs::OneRequest { last_step, buffer_part }),
    ensures
        request_record_contents(h.lists.2[q], h.opened.1.keys.parts, last_step),
{
    let (s, kind) = (h.lists.2[q], h.kinds[q]);
    lemma_recorded_lines(h, r, q as nat);
    assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
    lemma_named_lines(s, q, kind, kept_for(h, q));
    assert(batched_requests_of_kind(kind) == InvocationBatch::Last(last_step));
    assert(counted((named_run(h).param_names)(s.plan), s.args.ints, kind));
    reveal(rows_counted);
    reveal(request_record_contents);
}

/// How many steps ran before record `n + 1`: those before record `n` and its own. Before the first
/// record there are none.
pub proof fn lemma_ran_next(l: Seq<SubmittedInvocation>, n: int)
    requires
        0 <= n < l.len(),
    ensures
        steps_ran(l.take(0)) == 0 && steps_ran(l.take(n + 1)) == steps_ran(l.take(n))
            + l[n].steps.len(),
{
    assert(l.take(n + 1).drop_last() =~= l.take(n));
    assert(l.take(n + 1).last() == l[n]);
}

/// Records that run one step each run as many steps as there are records.
proof fn lemma_one_each(l: Seq<SubmittedInvocation>, n: int)
    requires
        0 <= n <= l.len(),
        forall|j: int| 0 <= j < n ==> (#[trigger] l[j]).steps.len() == 1,
    ensures
        steps_ran(l.take(n)) == n,
    decreases n,
{
    if n > 0 {
        lemma_one_each(l, n - 1);
        assert(l.take(n).drop_last() =~= l.take(n - 1));
        assert(l.take(n).last() == l[n - 1]);
    }
}

/// What the names' clauses say of record `q`: its kind is the one that verified startup gave its
/// plan, and what its batched requests run, name and count.
proof fn lemma_kind_lines<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
)
    requires
        0 <= q < h.lists.2.len(),
        names_recorded(h, r, q as nat) && kinds_opened_to(h, q as nat) && batched_requests_all_give(
            h,
            q as nat,
        ),
    ensures
        ({
            let (s, kind) = (h.lists.2[q], h.kinds[q]);
            &&& record_kind(kind)
                == h.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind()
            &&& q == 0 ==> kind is Load
            &&& kind is Load ==> s.steps == seq![StepId(0)] && s.names == load_names()
            &&& kind matches SubmittedAs::Tokens(b) ==> token_record_contents(
                s,
                h.opened.1.keys.parts,
                b,
                kept_for(h, q),
            ) && (serves_at(
                h.opened.1.keys.plans@[s.plan as int].stages@,
                h.links.input_stage,
                Use::BatchToken,
            ) || steps_all_give(b))
        }),
{
    let (s, kind) = (h.lists.2[q], h.kinds[q]);
    lemma_recorded_lines(h, r, q as nat);
    lemma_kinds_lines(h, q as nat);
    lemma_all_give_lines(h, q as nat);
    assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
    lemma_named_lines(s, q, kind, kept_for(h, q));
    if let SubmittedAs::Tokens(b) = kind {
        assert(counted((named_run(h).param_names)(s.plan), s.args.ints, kind));
        reveal(rows_counted);
    }
}

/// The plan of record `q`: which one it is, that its arguments fit it, and the kind that verified
/// startup gave it (`opened_kind`).
proof fn lemma_record_plan_right<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r),
        0 <= q < p.lists.2.len(),
    ensures
        ({
            let (s, c) = (p.lists.2[q], p.opened.1);
            &&& s.plan < c.raw.plans@.len() && (s.plan == c.load_plan <==> q == 0) && args_ok(
                d,
                s.plan,
                s.args,
            )
            &&& p.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() == opened_kind(
                c.raw,
                s.plan as int,
                s.plan == c.load_plan,
                by_request(c.raw.plans@[s.plan as int]),
            )
        }),
{
    let (s, c) = (p.lists.2[q], p.opened.1);
    lemma_path(p, d, r);
    lemma_records_are(p.lists.2, r);
    assert(s.plan == r.invocations[q].plan && s.args == r.invocations[q].args);
    lemma_opened_there(p, d, q);
    assert(s.plan == c.load_plan <==> q == 0) by {
        reveal(coral_runtime_execution::session::weights_sourced::loads_first);
    }
    lemma_path_args(p, d, r);
    lemma_records_args(d, r);
    assert(invocation_args_ok(d, r.invocations[q]));
    lemma_plan_kind(p.opened.0, c, p.host.0, s.plan as int);
}

/// The plan of record `q` is one of the opened deployment.
proof fn lemma_opened_there<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, q: int)
    requires
        path_state(p, d),
        0 <= q < p.lists.2.len(),
    ensures
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0) && p.lists.2[q].plan
            < p.opened.1.raw.plans@.len(),
{
    lemma_state(p, d);
    assert(p.lists.2[q].plan < d.plans.len()) by {
        reveal(plans_run);
    }
    assert(p.opened.1.raw.den() == d) by {
        reveal(opened_ok);
    }
    assert(d.plans.len() == p.opened.1.raw.plans@.len());
}

/// The kind that verified startup gave plan `p` is `opened_kind`.
proof fn lemma_plan_kind<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < c.raw.plans@.len(),
    ensures
        o.spec_plans()[p].spec_plan_invocation_kind() == opened_kind(
            c.raw,
            p,
            p == c.load_plan,
            by_request(c.raw.plans@[p]),
        ),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    assert(o.spec_plans()[p].spec_one_request() == by_request(c.raw.plans@[p])) by {
        reveal(plan_ok);
    }
    assert(kinds_opened(o.spec_plans(), c.raw, c.load_plan)) by {
        reveal(keys_opened);
    }
    reveal(kinds_opened);
}

/// Which plan record `s` at place `q` runs: the load is record 0 and no other, and its arguments
/// fit the plan.
// verus-lint: allow(no-new-open-spec): what a proof in another crate reads of one record's plan
pub open spec fn record_plan_right(
    d: Deployment,
    c: OpenCtx,
    s: SubmittedInvocation,
    q: int,
) -> bool {
    s.plan < c.raw.plans@.len() && (s.plan == c.load_plan <==> q == 0) && args_ok(d, s.plan, s.args)
}

/// What a record of its kind runs and names. Record 0 is the load. A batch record runs and names
/// what its batched requests do; where the plan samples each batch token, each step of a batched
/// request gives an output. `prev`: the steps whose outputs the GPU holds when the record starts.
// verus-lint: allow(no-new-open-spec): what a proof in another crate reads of one record's rows
pub open spec fn record_kind_contents(
    c: OpenCtx,
    input: StageId,
    s: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
) -> bool {
    &&& q == 0 ==> kind is Load
    &&& kind is Load ==> s.steps == seq![StepId(0)] && s.names == load_names()
    &&& kind matches SubmittedAs::Tokens(b) ==> token_record_contents(s, c.keys.parts, b, prev) && (
    serves_at(c.keys.plans@[s.plan as int].stages@, input, Use::BatchToken) || steps_all_give(b))
}

/// What record `s` at place `q` is: its plan, its kind, which is that of its plan (`opened_kind`),
/// and what a record of that kind runs and names. `prev`: the steps whose outputs the GPU holds
/// when the record starts (`kept_of`). It is empty where no plan leaves an output there
/// (`lemma_none_kept_of`).
// verus-lint: allow(no-new-open-spec): what a proof in another crate reads of one record; it is the ensures of `lemma_read_kind`
pub open spec fn record_contents(
    d: Deployment,
    c: OpenCtx,
    input: StageId,
    s: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
) -> bool {
    &&& record_plan_right(d, c, s, q)
    &&& record_kind(kind) == opened_kind(
        c.raw,
        s.plan as int,
        s.plan == c.load_plan,
        by_request(c.raw.plans@[s.plan as int]),
    )
    &&& record_kind_contents(c, input, s, q, kind, prev)
}

/// `record_contents` of record `q`, from the names' clauses and the path's.
proof fn lemma_record_contents<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        h.lists.2 == p.lists.2 && h.opened == p.opened,
        path_holds(p, d, r),
        0 <= q < p.lists.2.len(),
        names_recorded(h, r, q as nat) && kinds_opened_to(h, q as nat) && batched_requests_all_give(
            h,
            q as nat,
        ),
    ensures
        record_contents(
            d,
            p.opened.1,
            h.links.input_stage,
            p.lists.2[q],
            q,
            h.kinds[q],
            kept_for(h, q),
        ),
{
    lemma_kind_lines(h, r, q);
    lemma_record_plan_right(p, d, r, q);
}

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// For a session that nothing stopped: a run that it can be, its records, and what the path
    /// says of both.
    proof fn lemma_read_run(self) -> (w: Served)
        requires
            self.holds() && !self.stopped,
        ensures
            self.is_run(w) && self.run_holds(w) && w.d == self.startup.d,
            path_holds(self.path, w.d, w.r) && path_state(self.path, w.d),
            self.path.next == self.path.lists.0.len() && self.path.lists.0.len()
                == self.path.lists.2.len() && self.kinds.len() == self.path.lists.2.len(),
            self.path.lists.2.len() == self.own.ghost_readouts().collected
                + self.own.ghost_readouts().flights.len(),
            self.path.opened.1.deployment == self.startup.d && opened_ok::<B, K>(
                self.path.opened.0,
                self.path.opened.1,
                self.path.host.0,
            ),
    {
        let w = choose|w: Served| #[trigger] self.is_run(w);
        self.own.lemma_reads();
        lemma_state(self.path, self.startup.d);
        reveal(clauses::numbers_right);
        reveal(clauses::written_right);
        w
    }

    /// **How many records there are**: those that were collected and those in flight, with one kind
    /// for each.
    pub proof fn lemma_read_lens(self)
        requires
            self.holds() && !self.stopped,
        ensures
            self.path.lists.2.len() == self.own.ghost_readouts().collected
                + self.own.ghost_readouts().flights.len(),
            self.path.lists.0.len() == self.path.lists.2.len() && self.kinds.len()
                == self.path.lists.2.len() && self.kinds.len() > 0,
            self.path.opened.1.raw.den() == self.startup.d && self.path.opened.0.spec_plans().len()
                == self.path.opened.1.raw.plans@.len(),
            key_forms_ok(self.startup.d, self.path.opened.1.keys),
    {
        let w = self.lemma_read_run();
        reveal(clauses::names_right);
        reveal(clauses::numbers_right);
        lemma_recorded_lines(self.producer_session_parts(), w.r, 0);
        assert(names_recorded(self.producer_session_parts(), w.r, 0));
        reveal(opened_ok);
        reveal(keys_opened);
    }

    /// The step graph of the session's run is the engine's, whole: every step that was linked is in
    /// a record.
    proof fn lemma_read_step_graph(self, w: Served)
        requires
            self.holds() && !self.stopped && self.is_run(w),
        ensures
            step_graph_wf(w.r.step_graph) && steps_in_turn(w.r),
    {
        assert(self.run_holds(w));
        reveal(outputs_right);
        lemma_stitched_turns(w, self.links(), self.later);
        reveal(clauses::engine_right);
        reveal(clauses::caught_up);
        self.handle.lemma_steps();
        let steps = self.handle.steps();
        steps.lemma_step_graph_wf();
        assert(steps.step_graph().steps.take(self.ran() as int) =~= steps.step_graph().steps);
        assert(w.r.step_graph == steps.step_graph());
    }

    /// **The steps of record `q` come right after** those of the records before it (`steps_ran`,
    /// which `lemma_ran_next` counts).
    pub proof fn lemma_read_turn(self, q: int)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.2.len(),
        ensures
            self.path.lists.2[q].steps == Seq::new(
                self.path.lists.2[q].steps.len(),
                |i: int| StepId((steps_ran(self.path.lists.2.take(q)) + i) as nat),
            ),
    {
        let w = self.lemma_read_run();
        let l = self.path.lists.2;
        self.lemma_read_step_graph(w);
        lemma_path(self.path, w.d, w.r);
        lemma_records_are(l, w.r);
        assert forall|j: int| 0 <= j < l.len() implies (#[trigger] l[j]).steps
            == w.r.invocations[j].steps by {
            assert(w.r.invocations[j].steps == l[j].steps);
        }
        lemma_steps_are(w.r, l, q);
    }

    /// **The step of record `q` is step `q`**, when it and each record before it run one step.
    pub proof fn lemma_read_steps(self, q: int)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.2.len(),
            forall|j: int| 0 <= j <= q ==> (#[trigger] self.path.lists.2[j]).steps.len() == 1,
        ensures
            self.path.lists.2[q].steps == seq![StepId(q as nat)],
    {
        let l = self.path.lists.2;
        self.lemma_read_turn(q);
        lemma_one_each(l, q);
        assert(l[q].steps.len() == 1);
        assert(l[q].steps =~= seq![StepId(q as nat)]);
    }

    /// **What record `q` is** (`record_contents`): which plan, what kind, and what a record of that
    /// kind runs, names and counts.
    pub proof fn lemma_read_kind(self, q: int)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.2.len(),
        ensures
            record_contents(
                self.startup.d,
                self.path.opened.1,
                R::links(self.startup.rule.words()).input_stage,
                self.path.lists.2[q],
                q,
                self.kinds[q],
                kept_of(self.producer_session_parts(), q),
            ),
    {
        let w = self.lemma_read_run();
        self.lemma_read_names(w, q as nat);
        lemma_record_contents(self.producer_session_parts(), self.path, w.d, w.r, q);
    }

    /// **Under a rule with one edge record `q`, a record of tokens, names what its batch names and
    /// the kept outputs, to the letter**: the step before a batch token is the one ahead in its
    /// chain.
    pub proof fn lemma_read_plain(self, q: int, b: Batch)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.2.len() && self.kinds[q] == SubmittedAs::Tokens(b),
            R::links(self.startup.rule.words()).across == R::links(
                self.startup.rule.words(),
            ).input_edge,
        ensures
            self.path.lists.2[q].names == with_kept(
                self.kinds[q],
                frame_names(b.den(), StepId(0)),
                kept_of(self.producer_session_parts(), q),
            ),
    {
        let w = self.lemma_read_run();
        let (h, k) = (self.producer_session_parts(), q as nat);
        self.lemma_read_names(w, k);
        lemma_recorded_lines(h, w.r, k);
        assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
        lemma_named_lines(h.lists.2[q], q, h.kinds[q], kept_for(h, q));
        assert(self.run_holds(w));
        reveal(clauses::engine_right);
        self.handle.lemma_schema();
        let g = h.steps.schema();
        assert(carries_chain(g)) by {
            lemma_input_edge(g);
            lemma_step_graph_links(h.links);
            reveal(schema_links);
        }
        let s = h.lists.2[q];
        lemma_names_by_chain(s.names, b, kept_for(h, q), w.r.step_graph, g, s.steps);
    }

    /// **What record `q` of one request runs, names and counts** (`request_record_contents`). Its
    /// plan and its kind are in `lemma_read_kind`.
    pub proof fn lemma_read_last(self, q: int)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.2.len(),
        ensures
            self.kinds[q] matches SubmittedAs::OneRequest { last_step, .. }
                ==> request_record_contents(
                self.path.lists.2[q],
                self.path.opened.1.keys.parts,
                last_step,
            ),
    {
        let w = self.lemma_read_run();
        self.lemma_read_names(w, q as nat);
        if let SubmittedAs::OneRequest { last_step, buffer_part } = self.kinds[q] {
            lemma_last_lines(self.producer_session_parts(), w.r, q, last_step, buffer_part);
        }
    }

    /// The names' clauses of the session's run, up to record `k`.
    proof fn lemma_read_names(self, w: Served, k: nat)
        requires
            self.holds() && !self.stopped && self.is_run(w),
            k < self.path.lists.2.len(),
        ensures
            names_recorded(self.producer_session_parts(), w.r, k) && kinds_opened_to(
                self.producer_session_parts(),
                k,
            ) && batched_requests_all_give(self.producer_session_parts(), k),
    {
        let _ = self.lemma_read_run();
        assert(self.run_holds(w));
        reveal(clauses::names_right);
    }
}

} // verus!
