//! Delivery: the outputs that a record returned are given to the step rule and then to the
//! request's client (`Delivery::deliver`).
//!
//! The emitter ([`Emitter`]) decides nothing about a step: it takes candidates whose links, feeds
//! and runs are proved, and this module proves them. For each live request the handle keeps the
//! outputs that its next step may continue from: the branches of its latest delivery that kept a
//! step. That is the only place where an output is kept, one tensor per branch. The step that an
//! output follows is looked up when the output is delivered, never when it is submitted, so a
//! second record may be in flight before the first one's outputs are known.
use coral_runtime_session_tables::ids::InvocationId;
use coral_collections::few::{Few, FewOwned};
use coral_runtime_output_streams::emit::{Emitter, DeliveryOutcome};
use coral_runtime_output_streams::handoff::output_queues::WakerSink;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::{
    candidates_ok, first_ok, has_delivery, lemma_no_delivery, lemma_push, shape_of,
};
use coral_runtime_session_tables::lineage::{StepInputForm, StepSchema};
use coral_runtime_session_tables::numbers::AuxiliaryInput;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    aux_inputs::lists_aux_inputs,
    lineage::{step_graph_links, schema_links},
};
#[cfg(verus_keep_ghost)]
use crate::session::steps_took::reqs_aux_inputs_keyed;
use super::admission::admit_request;
#[cfg(verus_keep_ghost)]
use super::admission::answer::{admits, terms_of};
#[cfg(verus_keep_ghost)]
use super::admission::{one_more_asked, registered_rows};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::table_admitted;
use super::outputs::{OpenBranch, Outputs};
use super::{EngineHandle, StepHandle};
#[cfg(verus_keep_ghost)]
use crate::session::delivered::{
    history_ran, last_emitting, lemma_delivered_through, lemma_ran_later, lemma_ran_none,
    lemma_ran_push,
};
#[cfg(verus_keep_ghost)]
use crate::session::premises::delivered_upto;
use coral_runtime_output_streams::release::ReleasedItems;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::release::{
    released_items_match_gate, released_only_sent, trace_covers_admitted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::named_request;
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
use coral_spec::execution::session::SessionTrace;
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_output_streams::stream::Stream;
use coral_runtime_session_tables::refused::{Refused, CallRefusal};
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule;
use coral_runtime_plugin::plugin::step_rule::{Branch, Candidates, StepRule};
use coral_runtime_plugin::plugin::step_rule::Deliveries;
use coral_spec::model::eval::CodecEnv;
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::steps_owned;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StreamItem;
use coral_runtime_plugin::plugin::{End, Request, SubmitError};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

pub mod candidates;
pub(crate) mod grows;
mod kept;
pub mod places;
pub mod said;
#[cfg(test)]
pub(super) mod tests;
pub use candidates::{NotedToken, Readout, StepNote};
use candidates::{gather, LinkIx, Lists, SeenOutputs};
use said::{tell, Goes};
#[cfg(verus_keep_ghost)]
use said::DeliveredTokens;
#[cfg(verus_keep_ghost)]
use said::{lemma_said_less, lemma_said_none, said_ok};
#[cfg(verus_keep_ghost)]
use places::{
    each_placed, output_places_returned, lemma_end_placed, lemma_gave, lemma_gave_left,
    lemma_gave_more, lemma_gave_others, lemma_new_placed, lemma_one_given, lemma_one_placed,
    lemma_outs_given, lemma_placed_group, out_reqs, placed_for, places_cover,
};
#[cfg(verus_keep_ghost)]
use candidates::{
    all_open, readout_proved, cands, gathered, not_delivered, lemma_gathered, lemma_open_first,
    lemma_open_kept, lemma_open_next, lemma_open_other, same_request_and_record, step_of, steps_in,
    lemma_open_came, lemma_open_later,
};

verus! {

/// What a delivery did, for the policy.
pub struct DeliveryReport {
    /// Whether a step was kept. If so, the request continues from `next`, and not from what it had.
    pub kept: bool,
    /// Where the request continues, as the step rule said.
    pub next: Few<Branch>,
    /// Whether the request is over.
    pub ended: bool,
    /// How this delivery ended the request. `None`: it continues, or was already over.
    pub end: Option<End>,
}

/// `d.how` says how the delivery from `e0` to `e1` ended request `q`, if it did.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn request_end_recorded<S, W>(
    e0: Emitter<S, W>,
    e1: Emitter<S, W>,
    q: ReqId,
    d: DeliveryReport,
) -> bool {
    &&& d.end is Some ==> e0.request_is_served(q) && e1.end_of(q) == d.end
    &&& e0.request_is_served(q) && !e1.request_is_served(q) ==> d.end is Some
}

/// **Where request `q` continues** after a delivery of the outputs `outs` that kept a step: for
/// each branch that the answer `d` names, the engine holds an output. If no step was kept, the
/// request continues from what it had, and nothing is said here.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn next_branches_have_outputs(
    table: Outputs,
    q: ReqId,
    outs: Seq<Readout>,
    d: DeliveryReport,
) -> bool {
    !d.ended && d.kept ==> forall|i: int|
        0 <= i < d.next@.len() ==> (#[trigger] d.next@[i]).candidate < outs.len() && table.of_step(
            q,
            StepId(outs[d.next@[i].candidate as int].note.step as nat),
        ) is Some
}

/// The emitter, and the step rule's links. The handle's [`Outputs`] has what each live request may
/// continue from.
#[verifier::reject_recursive_types(S)]
#[verifier::reject_recursive_types(W)]
pub struct Delivery<S, W> {
    pub(crate) emit: Emitter<S, W>,
    pub(crate) links: Links,
    ix: LinkIx,
}

/// The entries of `open` are right, and exist exactly for the live requests that had a delivery.
#[verifier::opaque]
spec fn table_ok<S, W>(
    emit: Emitter<S, W>,
    open: Map<u64, Vec<OpenBranch>>,
    v: SeenOutputs,
) -> bool {
    &&& forall|k: u64| #[trigger]
        open.contains_key(k) ==> {
            &&& all_open(emit.history(), v, ReqId(k), open[k]@)
            &&& has_delivery(emit.history(), ReqId(k))
            &&& emit.request_is_served(ReqId(k))
        }
    &&& forall|q: ReqId| #[trigger]
        emit.request_is_served(q) && !open.contains_key(q.0) ==> !has_delivery(emit.history(), q)
}

/// Every request except `q` is live in `new` exactly if it is in `old`, and the history of `new` is
/// that of `old`, or has one more entry, of `q`.
spec fn others_same<S, W>(
    old: Emitter<S, W>,
    new: Emitter<S, W>,
    q: ReqId,
    s: Option<step_rule::Delivered<S>>,
) -> bool {
    &&& forall|p: ReqId| p != q ==> #[trigger] new.request_is_served(p) == old.request_is_served(p)
    &&& match s {
        Some(s) => new.history() == old.history().push(s) && s.req == q,
        None => new.history() == old.history(),
    }
}

/// The delivery of one request keeps every other request's entry right. It keeps the request's own
/// entry right if that is what the request continues from.
proof fn lemma_table<S, W>(
    old: Emitter<S, W>,
    new: Emitter<S, W>,
    before: Map<u64, Vec<OpenBranch>>,
    after: Map<u64, Vec<OpenBranch>>,
    v: SeenOutputs,
    q: ReqId,
    s: Option<step_rule::Delivered<S>>,
)
    requires
        table_ok(old, before, v),
        others_same(old, new, q, s),
        after.remove(q.0) == before.remove(q.0),
        after.contains_key(q.0) ==> {
            &&& all_open(new.history(), v, q, after[q.0]@)
            &&& has_delivery(new.history(), q)
            &&& new.request_is_served(q)
        },
        new.request_is_served(q) && !after.contains_key(q.0) ==> !has_delivery(new.history(), q),
    ensures
        table_ok(new, after, v),
{
    reveal(table_ok);
    assert forall|p: ReqId| p != q implies #[trigger] has_delivery(new.history(), p)
        == has_delivery(old.history(), p) by {
        if let Some(s) = s {
            lemma_push(old.history(), s, p);
        }
    }
    assert forall|k: u64| #[trigger] after.contains_key(k) implies all_open(
        new.history(),
        v,
        ReqId(k),
        after[k]@,
    ) && has_delivery(new.history(), ReqId(k)) && new.request_is_served(ReqId(k)) by {
        if k != q.0 {
            assert(after.remove(q.0).contains_key(k) && after.remove(q.0)[k] == after[k]);
            assert(before.remove(q.0)[k] == before[k] && before.contains_key(k));
            if let Some(s) = s {
                lemma_open_other(old.history(), s, v, ReqId(k), after[k]@);
            }
        }
    }
    assert forall|p: ReqId| #[trigger]
        new.request_is_served(p) && !after.contains_key(p.0) implies !has_delivery(
        new.history(),
        p,
    ) by {
        if p != q {
            assert(p.0 != q.0) by {
                if p.0 == q.0 {
                    assert(p == q);
                }
            }
            assert(!before.contains_key(p.0)) by {
                if before.contains_key(p.0) {
                    assert(before.remove(q.0).contains_key(p.0));
                    assert(after.remove(q.0).contains_key(p.0));
                }
            }
            assert(old.request_is_served(p));
        }
    }
}

/// If a request ended with nothing logged, the table is right without its entry.
proof fn lemma_table_gone<S, W>(
    old: Emitter<S, W>,
    new: Emitter<S, W>,
    before: Map<u64, Vec<OpenBranch>>,
    v: SeenOutputs,
    q: ReqId,
)
    requires
        table_ok(old, before, v),
        others_same(old, new, q, None),
        !new.request_is_served(q),
    ensures
        table_ok(new, before.remove(q.0), v),
{
    assert(before.remove(q.0).remove(q.0) =~= before.remove(q.0));
    lemma_table(old, new, before, before.remove(q.0), v, q, None);
}

/// What `store_next_branches` starts from: the table and the emitter before, the logged entry, and
/// what the facts speak of.
type BranchStoreContext<S, W> = (
    Map<u64, Vec<OpenBranch>>,
    Emitter<S, W>,
    step_rule::Delivered<S>,
    SeenOutputs,
);

impl<S, W> Delivery<S, W> {
    /// Every delivery so far, in order.
    pub closed spec fn history(&self) -> Deliveries<S> {
        self.emit.history()
    }

    /// The emitter.
    pub closed spec fn emitter(&self) -> Emitter<S, W> {
        self.emit
    }

    /// The history is the emitter's.
    pub proof fn lemma_history(&self)
        ensures
            self.history() == self.emitter().history(),
    {
    }

    /// The emitter, to read.
    pub fn emit_ref(&self) -> (e: &Emitter<S, W>)
        ensures
            *e == self.emitter(),
    {
        &self.emit
    }

    /// The step rule's links.
    pub closed spec fn links(&self) -> LinksV {
        self.links@
    }

    /// The rule's links, as verified startup read them.
    pub fn links_ref(&self) -> (l: &Links)
        ensures
            l@ == self.links(),
    {
        &self.links
    }

    /// **The invariant**, for the step schema `g` and `w`, what the requests were served with.
    pub closed spec fn inv<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    ) -> bool {
        &&& self.emit.inv(rule)
        &&& self.links@ == R::links(rule.words())
        &&& self.ix.of_links(g, self.links@)
        &&& self.emit.invocations_only_admitted(w.m)
        &&& rule.log_ok(w, self.emit.history())
        &&& steps_owned(w.m, self.emit.history())
        &&& history_ran(w, self.links@.output, self.emit.history())
        &&& table_ok(
            self.emit,
            open.table(),
            SeenOutputs { served: w, links: self.links@, schema: g },
        )
        &&& said_ok(open.said(), self.emit.history(), g, w.sem.codecs)
    }

    /// The emitter's own invariant holds, and the history is the emitter's.
    pub proof fn lemma_emit<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    )
        requires
            self.inv(open, rule, g, w),
        ensures
            self.emitter().inv(rule) && self.emitter().history() == self.history(),
    {
    }

    /// The links are the rule's.
    pub proof fn lemma_own_links<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    )
        requires
            self.inv(open, rule, g, w),
        ensures
            self.links() == R::links(rule.words()),
    {
    }

    /// The table names only admitted requests.
    pub proof fn lemma_records<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    )
        requires
            self.inv(open, rule, g, w),
        ensures
            self.emitter().invocations_only_admitted(w.m),
    {
    }

    /// The table has an entry only for a request that is still served.
    pub proof fn lemma_table_live<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
        q: ReqId,
    )
        requires
            self.inv(open, rule, g, w),
            open.table().contains_key(q.0),
        ensures
            self.emitter().request_is_served(q),
    {
        reveal(table_ok);
        assert(ReqId(q.0) == q);
    }

    /// **The delivered tokens kept for a client are what its request kept**: its input tokens mean
    /// the same as the outputs, one for one, and the kept step gave the last of them.
    pub proof fn lemma_delivered_tokens_kept<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
        q: ReqId,
    )
        requires
            self.inv(open, rule, g, w) && open.said().contains_key(q.0),
        ensures
            said::all_said(open.said()[q.0], self.history(), q, g, w.sem.codecs),
    {
        reveal(said_ok);
        assert(ReqId(q.0) == q);
    }

    /// **The request table holds what the clients submitted** (`table_admitted`): each request in
    /// it was admitted, by the rule, with its own input, and has its own seed when it gave one.
    pub(crate) proof fn lemma_table<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    )
        requires
            self.inv(open, rule, g, w),
        ensures
            table_admitted(w.m, self.emitter().submitted(), *rule),
    {
        self.emit.lemma_table_admitted(rule, w.m);
    }

    /// **What the release claim's statements about a client need of the history**, in the run `r2`:
    /// the session's run, or that run together with what the devices did (`lemma_same_choices`
    /// gives `run_extends`). It is read between records, if every emission of the run is from
    /// records `0..=k`. Then the rule's log holds, each delivered step is its own request's, every
    /// delivery is from records `0..=k`, and every delivered output is one that its record emitted
    /// for the step. So `k` is the last collected record or a later one that has finished. A call
    /// that ends a request after a fault logs nothing, so this also holds of a session that has
    /// stopped.
    pub proof fn lemma_delivered<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
        r2: Run,
        k: nat,
    )
        requires
            self.inv(open, rule, g, w),
            step_rule::run_extends(w.r, r2),
            k < r2.invocations.len(),
            step_rule::run_below(r2, cut(r2, k), k + 1),
            forall|i: int|
                0 <= i < r2.emitted.len() ==> (#[trigger] r2.emitted[i]).invocation
                    <= last_emitting(r2, k),
        ensures
            rule.log_ok(Served { r: r2, ..w }, self.history()),
            steps_owned(w.m, self.history()),
            delivered_upto(Served { r: r2, ..w }, self.history(), k),
            history_ran(Served { r: r2, ..w }, R::links(rule.words()).output, self.history()),
    {
        let (w2, h) = (Served { r: r2, ..w }, self.emit.history());
        assert(step_rule::requests_kept(w.m, w.m)) by {
            reveal(step_rule::requests_kept);
        }
        rule.lemma_extend(w, w2, h);
        lemma_ran_later(w, w2, self.links@.output, h);
        lemma_delivered_through(w2, self.links@.output, h, k);
    }

    /// A delivery over the emitter `emit`, for the step schema `g`. `None`: the schema lacks an
    /// edge that the rule's links name.
    #[cfg(test)]
    pub(crate) fn new(emit: Emitter<S, W>, links: Links, g: &StepSchema) -> (d: Option<Self>)
        ensures
            d matches Some(d) ==> d.emitter() == emit && d.links() == links@,
    {
        let ix = LinkIx::find(g, &links)?;
        Some(Delivery { emit, links, ix })
    }

    /// A delivery over an emitter that admitted nothing, for a session with no output. The
    /// invariant holds of every run whose request table is empty, since nothing was delivered in
    /// any. `None`: the schema lacks an edge that the rule's links name.
    pub(crate) fn start<O: OpList, R: StepRule<O, ReqState = S>>(
        emit: Emitter<S, W>,
        links: Links,
        g: &StepSchema,
        open: &Outputs,
        rule: &R,
    ) -> (d: Option<Self>)
        requires
            emit.inv(rule),
            emit.history() == Deliveries::<S>::empty(),
            emit.admitted() == Map::<
                ReqId,
                coral_runtime_output_streams::emit::AdmissionRecord,
            >::empty(),
            links@ == R::links(rule.words()),
            open.table() == Map::<u64, Vec<OpenBranch>>::empty(),
            open.said() == Map::<u64, DeliveredTokens>::empty(),
        ensures
            d matches Some(d) ==> d.emitter() == emit && forall|w: Served|
                w.m == Map::<ReqId, coral_spec::serving::request::ReqSpec>::empty()
                    ==> #[trigger] d.inv(open, rule, *g, w),
    {
        let ix = LinkIx::find(g, &links)?;
        let d = Delivery { emit, links, ix };
        proof {
            d.lemma_started(open, rule, *g);
        }
        Some(d)
    }

    /// The invariant holds before anything was admitted or delivered: of the run it reads only the
    /// request table, which is empty.
    proof fn lemma_started<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
    )
        requires
            self.emit.inv(rule),
            self.emit.history() == Deliveries::<S>::empty(),
            self.emit.admitted() == Map::<
                ReqId,
                coral_runtime_output_streams::emit::AdmissionRecord,
            >::empty(),
            self.links@ == R::links(rule.words()),
            self.ix.of_links(g, self.links@),
            open.table() == Map::<u64, Vec<OpenBranch>>::empty(),
            open.said() == Map::<u64, DeliveredTokens>::empty(),
        ensures
            forall|w: Served|
                w.m == Map::<ReqId, coral_spec::serving::request::ReqSpec>::empty()
                    ==> #[trigger] self.inv(open, rule, g, w),
    {
        assert forall|w: Served|
            w.m == Map::<
                ReqId,
                coral_spec::serving::request::ReqSpec,
            >::empty() implies #[trigger] self.inv(open, rule, g, w) by {
            rule.lemma_init(w);
            self.emit.lemma_records(w.m);
            reveal(steps_owned);
            lemma_ran_none::<S>(w, self.links@.output);
            lemma_said_none(self.emit.history(), g, w.sem.codecs);
            assert(table_ok(
                self.emit,
                open.table(),
                SeenOutputs { served: w, links: self.links@, schema: g },
            )) by {
                reveal(table_ok);
                assert forall|q: ReqId| #[trigger]
                    self.emit.request_is_served(q) implies !has_delivery(
                    self.emit.history(),
                    q,
                ) by {
                    self.emit.lemma_not_delivered(rule, q);
                }
            }
        }
    }

    /// The invariant still holds as the run and the request table grow.
    pub proof fn lemma_later<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
        w2: Served,
    )
        requires
            self.inv(open, rule, g, w),
            w2.sem == w.sem && w2.d == w.d,
            step_rule::run_extends(w.r, w2.r),
            step_rule::requests_kept(w.m, w2.m),
            self.emitter().invocations_only_admitted(w2.m),
        ensures
            self.inv(open, rule, g, w2),
    {
        let h = self.emit.history();
        rule.lemma_extend(w, w2, h);
        step_rule::lemma_owned_extends(w.m, w2.m, h);
        lemma_ran_later(w, w2, self.links@.output, h);
        reveal(table_ok);
        assert forall|k: u64| #[trigger] open.table().contains_key(k) implies all_open(
            h,
            SeenOutputs { served: w2, links: self.links@, schema: g },
            ReqId(k),
            open.table()[k]@,
        ) by {
            lemma_open_later(
                h,
                SeenOutputs { served: w, links: self.links@, schema: g },
                w2,
                ReqId(k),
                open.table()[k]@,
            );
        }
    }

    /// The invariant reads the outputs only by the clients' numbers, and does not depend on which
    /// client a later run belongs to.
    pub(crate) proof fn lemma_same_table<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        open2: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    )
        requires
            self.inv(open, rule, g, w),
            open2.table() == open.table() && open2.said() == open.said(),
        ensures
            self.inv(open2, rule, g, w),
    {
    }

    /// **A delivered output that a step may continue from is the output of that very step**
    /// (`EngineHandle::output`): the step is one of its request's own, and a record of the run
    /// emitted the output for it. So a row that feeds it feeds what the request's own step gave.
    pub proof fn lemma_output_came<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        h: &EngineHandle<O, R>,
        w: Served,
        t: StepHandle,
    )
        requires
            self.inv(&h.outputs(), &h.rule(), h.steps().schema(), w),
            h.output(t) is Some,
        ensures
            h.steps().fact(t) matches Some(f) && f.step matches Some(p) && w.m.contains_key(
                h.outputs().client(f.req),
            ) && w.m[h.outputs().client(f.req)].own.contains(p) && exists|k: nat| #[trigger]
                step_rule::emitted_at(
                    w.sem,
                    w.r,
                    k,
                    p,
                    R::links(h.rule().words()).output,
                    h.output(t)->0,
                ),
    {
        let f = h.steps().fact(t)->0;
        let (p, outs) = (f.step->0, h.outputs());
        let q = outs.client(f.req);
        let v = SeenOutputs { served: w, links: self.links@, schema: h.steps().schema() };
        let b = outs.lemma_branch_of(q, p);
        assert(all_open(self.emit.history(), v, q, outs.table()[q.0]@)) by {
            reveal(table_ok);
            assert(ReqId(q.0) == q);
        }
        lemma_open_came(self.emit.history(), v, q, outs.table()[q.0]@, b);
        let x = outs.table()[q.0]@[b];
        let n = R::links(h.rule().words()).output;
        assert(h.steps().fact(t) is Some && f.step == Some(p) && StepId(x.step as nat) == p);
        assert(h.output(t) == Some(x.out@) && v.links.output == n);
        let k = choose|k: nat| #[trigger]
            step_rule::emitted_at(
                v.served.sem,
                v.served.r,
                k,
                StepId(x.step as nat),
                v.links.output,
                x.out@,
            );
        assert(step_rule::emitted_at(w.sem, w.r, k, p, n, h.output(t)->0));
        assert(w.m.contains_key(q) && w.m[q].own.contains(p));
    }

    /// The invariant holds with another emitter that delivered nothing more, serves only what this
    /// one served or requests that it admitted, and holds any places.
    proof fn lemma_emitter<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        old: &Self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    )
        requires
            old.inv(open, rule, g, w),
            self.emit.inv(rule),
            self.links == old.links && self.ix == old.ix,
            self.emit.extends(&old.emit),
            self.emit.history() == old.emit.history(),
            forall|q: ReqId| #[trigger]
                old.emit.request_is_served(q) ==> self.emit.request_is_served(q),
            forall|q: ReqId| #[trigger]
                self.emit.request_is_served(q) ==> old.emit.request_is_served(q)
                    || !old.emit.admitted().contains_key(q),
        ensures
            self.inv(open, rule, g, w),
    {
        self.emit.lemma_records_kept(&old.emit, w.m);
        reveal(table_ok);
        assert forall|q: ReqId| #[trigger]
            self.emit.request_is_served(q) && !open.table().contains_key(q.0) implies !has_delivery(
            self.emit.history(),
            q,
        ) by {
            if !old.emit.request_is_served(q) {
                old.emit.lemma_not_delivered(rule, q);
            }
        }
    }

    /// **Admits a request** (`admission::admit_request`): it is served from here on, and nothing
    /// was delivered to it.
    pub(crate) fn admit<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        h: &mut EngineHandle<O, R>,
        r: Request,
        aux_inputs: Vec<AuxiliaryInput>,
        gate: &mut Gate,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    ) -> (res: Result<(ReqId, StepHandle, Stream<W>, Tracked<ReleasedItems>), SubmitError>)
        requires
            Gate::id(old(gate)) == old(self).emitter().gate() && Gate::asked(old(gate)) == old(
                self,
            ).emitter().submitted(),
            old(self).inv(&old(h).outputs(), &old(h).rule(), g, w),
            old(h).inv(),
            old(self).emitter().next_id() >= old(h).steps().next_req(),
            lists_aux_inputs(
                R::links(old(h).rule().words()),
                old(h).steps().ledger(),
                r.den(),
                aux_inputs@,
            ),
            schema_links(old(h).steps().schema()) == step_graph_links(
                R::links(old(h).rule().words()),
            ),
        ensures
            Gate::same_server(final(gate), old(gate)) && Gate::asked(final(gate))
                == final(self).emitter().submitted(),
            forall|p: ReqId| #[trigger] Gate::given(final(gate), p) == Gate::given(old(gate), p),
            final(self).inv(&final(h).outputs(), &final(h).rule(), g, w),
            final(h).inv(),
            final(self).emitter().next_id() >= final(h).steps().next_req(),
            final(h).name() == old(h).name() && final(h).states_name() == old(h).states_name()
                && final(h).rule() == old(h).rule() && final(h).outputs() == old(h).outputs(),
            final(h).pages() == old(h).pages() && final(h).broken() == old(h).broken(),
            final(h).chain_stores() == old(h).chain_stores() && final(h).issuer() == old(
                h,
            ).issuer(),
            final(h).steps().same_steps(old(h).steps()) && final(h).steps().ledger() == old(
                h,
            ).steps().ledger(),
            reqs_aux_inputs_keyed(R::links(old(h).rule().words()), old(h).steps().requests())
                ==> reqs_aux_inputs_keyed(
                R::links(old(h).rule().words()),
                final(h).steps().requests(),
            ),
            final(h).steps().all_steps_unchanged(old(h).steps()),
            // Every request that was registered before is unchanged, and the new one is registered
            // as admitted.
            one_more_asked(
                old(self).emitter().admitted(),
                final(self).emitter().admitted(),
                old(self).emitter().next_id(),
                old(h).steps().requests(),
                final(h).steps().requests(),
            ),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            final(self).history() == old(self).history(),
            forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(self).emitter(), m) ==> each_placed(final(self).emitter(), m),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(self).emitter(), m) ==> places_cover(final(self).emitter(), m),
            forall|p: ReqId| #[trigger]
                old(self).emitter().request_is_served(p)
                    ==> final(self).emitter().request_is_served(p),
            forall|p: ReqId| #[trigger]
                final(self).emitter().request_is_served(p) ==> old(
                    self,
                ).emitter().request_is_served(p) || !old(self).emitter().admitted().contains_key(p),
            !(res matches Err(SubmitError::Faulted)),
            res matches Err(SubmitError::Busy) ==> old(self).emitter().cannot_admit(),
            res is Ok ==> admits(terms_of(old(self).emitter(), *old(h)), r.den()),
            terms_of(final(self).emitter(), *final(h)) == terms_of(old(self).emitter(), *old(h)),
            match res {
                Ok((q, t, s, d)) => {
                    &&& s.gate() == final(self).emitter().gate() && s.asks() == Gate::asks(
                        old(gate),
                    ) && d@.id() == final(self).emitter().released_items_id(q) && d@@ == Seq::<
                        StreamItem,
                    >::empty()
                    &&& !old(self).emitter().admitted().contains_key(q)
                    &&& final(self).emitter().admitted().dom() == old(
                        self,
                    ).emitter().admitted().dom().insert(q)
                    &&& final(self).emitter().admitted()[q].input == r.den()
                    &&& final(self).emitter().request_is_served(q) && !has_delivery(
                        final(self).history(),
                        q,
                    )
                    &&& s.ident().session == final(self).emitter().emitter_id() && s.req_of() == q
                        && s.request_of() == r.den()
                    &&& s.items() == Seq::<StreamItem>::empty() && !s.ended_of()
                    &&& registered_rows(
                        final(h).steps(),
                        t,
                        q,
                        old(h).steps().schema().input_form,
                        r.inputs@[0].data@,
                    )
                    &&& final(h).steps().next_req() == q.0 + 1
                },
                Err(_) => {
                    &&& *final(h) == *old(h)
                    &&& final(self).emitter().admitted() == old(self).emitter().admitted()
                    &&& final(self).emitter().next_id() == old(self).emitter().next_id()
                    &&& forall|p: ReqId| #[trigger]
                        final(self).emitter().request_is_served(p) == old(
                            self,
                        ).emitter().request_is_served(p)
                },
            },
    {
        let ghost before = *self;
        let res = admit_request(&mut self.emit, h, r, aux_inputs, gate);
        proof {
            self.lemma_emitter(&before, &h.outputs(), &h.rule(), g, w);
            Emitter::lemma_extends_next(&before.emit, &self.emit);
            if res is Ok {
                before.emit.lemma_not_delivered(&h.rule(), res->Ok_0.0);
            }
        }
        res
    }

    /// **Releases what waits to be sent**, for request `only` or for all of them
    /// ([`Emitter::release_pending_items`]), once it is known what the session did: the claim is
    /// shown for every token. Everything stated about the requests still holds. `false`: a client
    /// held its list at that moment, and what waits for it keeps waiting.
    pub fn let_out<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        h: &EngineHandle<O, R>,
        only: Option<&ReqId>,
        gate: &mut Gate,
        released_by_request: &mut Tracked<Map<ReqId, ReleasedItems>>,
        now: (Ghost<SessionTrace>, Tracked<&DeviceRecordsSeen>, Ghost<(StepSchema, Served)>),
        wake: &mut impl WakerSink<W>,
    ) -> (all: bool)
        requires
            old(self).inv(&h.outputs(), &h.rule(), now.2@.0, now.2@.1),
            released_items_match_gate(&old(self).emitter(), old(gate), old(released_by_request)@)
                && trace_covers_admitted(&old(self).emitter(), old(gate), now.0@, now.1@),
        ensures
            final(self).inv(&h.outputs(), &h.rule(), now.2@.0, now.2@.1)
                && final(self).same_except_released(old(self)) && final(self).emitter().inv(
                &h.rule(),
            ),
            released_items_match_gate(
                &final(self).emitter(),
                final(gate),
                final(released_by_request)@,
            ) && released_only_sent(
                &final(self).emitter(),
                old(gate),
                final(gate),
                named_request(only),
            ),
    {
        let ghost before = *self;
        let all = self.emit.release_pending_items::<O, R>(
            h.rule_ref(),
            only,
            gate,
            released_by_request,
            (now.0, now.1),
            wake,
        );
        proof {
            Emitter::lemma_same_except_released(&before.emit, &self.emit);
            self.lemma_emitter(&before, &h.outputs(), &h.rule(), now.2@.0, now.2@.1);
        }
        all
    }

    /// This is `old`, except for what was released since ([`Emitter::same_except_released`]).
    pub closed spec fn same_except_released(&self, old: &Self) -> bool {
        self.links == old.links && self.ix == old.ix && self.emit.same_except_released(&old.emit)
    }

    /// The invariant holds after a release for every run for which it held before.
    pub proof fn lemma_same_except_released_inv<O: OpList, R: StepRule<O, ReqState = S>>(
        a: &Self,
        b: &Self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
    )
        requires
            b.same_except_released(a) && a.inv(open, rule, g, w) && b.emitter().inv(rule),
        ensures
            b.inv(open, rule, g, w),
    {
        Emitter::lemma_same_except_released(&a.emit, &b.emit);
        b.lemma_emitter(a, open, rule, g, w);
    }

    /// What `same_except_released` leaves unchanged.
    pub proof fn lemma_same_except_released(a: &Self, b: &Self)
        requires
            b.same_except_released(a),
        ensures
            b.emitter().same_except_released(&a.emitter()) && b.history() == a.history()
                && b.links() == a.links(),
    {
        Emitter::lemma_same_except_released(&a.emit, &b.emit);
    }

    /// **Draws a number for a later run of a request** ([`Emitter::draw_number`]): it admits no
    /// request and delivers nothing.
    pub(crate) fn draw_number<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        open: &Outputs,
        rule: &R,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    ) -> (q: Option<ReqId>)
        requires
            old(self).inv(open, rule, g, w),
        ensures
            final(self).inv(open, rule, g, w),
            final(self).history() == old(self).history(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            final(self).emitter().limit() == old(self).emitter().limit()
                && final(self).emitter().numbers() == old(self).emitter().numbers()
                && final(self).emitter().gate() == old(self).emitter().gate()
                && final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            forall|p: ReqId| #[trigger]
                final(self).emitter().request_is_served(p) == old(self).emitter().request_is_served(
                    p,
                ),
            forall|p: ReqId| #[trigger]
                final(self).emitter().reserved_places(p) == old(self).emitter().reserved_places(p),
            forall|p: ReqId| #[trigger]
                final(self).emitter().end_of(p) == old(self).emitter().end_of(p),
            forall|p: ReqId| #[trigger]
                final(self).emitter().sent_to(p) == old(self).emitter().sent_to(p),
            forall|p: ReqId| #[trigger]
                final(self).emitter().released_items_id(p) == old(self).emitter().released_items_id(
                    p,
                ),
            match q {
                Some(q) => q.0 == old(self).emitter().next_id() && q.0 < u64::MAX
                    && final(self).emitter().next_id() == q.0 + 1 && !old(
                    self,
                ).emitter().admitted().contains_key(q),
                None => *final(self) == *old(self),
            },
    {
        let ghost before = *self;
        let q = self.emit.draw_number::<O, R>(rule);
        proof {
            self.lemma_emitter(&before, open, rule, g, w);
        }
        q
    }

    /// Reserves a place in the queue of request `q` for one more output. `false`: the request is
    /// not served any more, or its queue is full.
    pub(crate) fn reserve<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        open: &Outputs,
        rule: &R,
        q: &ReqId,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    ) -> (b: bool)
        requires
            old(self).inv(open, rule, g, w),
        ensures
            final(self).inv(open, rule, g, w),
            final(self).history() == old(self).history(),
            final(self).emitter().next_id() == old(self).emitter().next_id(),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            forall|p: ReqId| #[trigger]
                final(self).emitter().request_is_served(p) == old(self).emitter().request_is_served(
                    p,
                ),
            b ==> old(self).emitter().request_is_served(*q),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).emitter().reserved_places(p) == old(
                    self,
                ).emitter().reserved_places(p),
            final(self).emitter().reserved_places(*q) == old(self).emitter().reserved_places(*q)
                + if b {
                1nat
            } else {
                0nat
            },
            b ==> forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(self).emitter(), m) ==> each_placed(
                    final(self).emitter(),
                    m.insert(*q),
                ),
            !b ==> forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(self).emitter(), m) ==> each_placed(final(self).emitter(), m),
            b ==> forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(self).emitter(), m) ==> places_cover(
                    final(self).emitter(),
                    m.insert(*q),
                ),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(self).emitter(), m) ==> places_cover(final(self).emitter(), m),
    {
        let ghost before = *self;
        let b = self.emit.reserve(rule, q);
        proof {
            if b {
                before.emit.lemma_live_admitted(rule, *q);
                lemma_one_placed(before.emit, self.emit, *q);
            } else {
                lemma_new_placed(before.emit, self.emit);
            }
            self.lemma_emitter(&before, open, rule, g, w);
            Emitter::lemma_extends_next(&before.emit, &self.emit);
            Emitter::lemma_extends_admitted(&before.emit, &self.emit);
        }
        b
    }

    /// Gives back a place of request `q`, for a record that was refused.
    pub(crate) fn release<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        open: &Outputs,
        rule: &R,
        q: &ReqId,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    )
        requires
            old(self).inv(open, rule, g, w),
        ensures
            final(self).inv(open, rule, g, w),
            final(self).history() == old(self).history(),
            final(self).emitter().next_id() == old(self).emitter().next_id(),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            forall|p: ReqId| #[trigger]
                final(self).emitter().request_is_served(p) == old(self).emitter().request_is_served(
                    p,
                ),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).emitter().reserved_places(p) == old(
                    self,
                ).emitter().reserved_places(p),
            final(self).emitter().reserved_places(*q) == if old(self).emitter().reserved_places(*q)
                > 0 {
                (old(self).emitter().reserved_places(*q) - 1) as nat
            } else {
                0nat
            },
            (old(self).emitter().request_is_served(*q) ==> old(self).emitter().reserved_places(*q)
                > 0) ==> output_places_returned(old(self).emitter(), final(self).emitter(), *q, 1),
            forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(self).emitter(), m.insert(*q)) ==> each_placed(
                    final(self).emitter(),
                    m,
                ),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(self).emitter(), m.insert(*q)) ==> places_cover(
                    final(self).emitter(),
                    m,
                ),
    {
        let ghost before = *self;
        self.emit.release(rule, q);
        proof {
            lemma_one_given(before.emit, self.emit, *q);
            self.lemma_emitter(&before, open, rule, g, w);
            Emitter::lemma_extends_next(&before.emit, &self.emit);
            Emitter::lemma_extends_admitted(&before.emit, &self.emit);
        }
    }

    /// **Ends request `q`** with `why`, for a client that left or a server that stops, and removes
    /// the outputs that it could continue from.
    pub(crate) fn end<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        open: &mut Outputs,
        rule: &R,
        q: &ReqId,
        why: End,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    )
        requires
            old(self).inv(old(open), rule, g, w),
            !(why is Done),
        ensures
            final(self).inv(final(open), rule, g, w),
            final(self).history() == old(self).history(),
            final(self).emitter().next_id() >= old(self).emitter().next_id(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(self).emitter(), m) ==> each_placed(final(self).emitter(), m),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(self).emitter(), m) ==> places_cover(final(self).emitter(), m),
            final(open).table().remove(q.0) == old(open).table().remove(q.0),
            final(open).client_by_later_run() == old(open).client_by_later_run(),
            !final(self).emitter().request_is_served(*q),
            old(self).emitter().request_is_served(*q) ==> final(self).emitter().end_of(*q) == Some(
                why,
            ),
            forall|p: ReqId| #[trigger]
                old(self).emitter().end_of(p) is Some ==> final(self).emitter().end_of(p) == old(
                    self,
                ).emitter().end_of(p),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).emitter().request_is_served(p) == old(
                    self,
                ).emitter().request_is_served(p),
    {
        let ghost (before, told) = (open.open@, open.said@);
        let _ = open.open.remove(&q.0);
        let _ = open.said.remove(&q.0);
        assert(open.open@ =~= before.remove(q.0));
        assert(open.open@.remove(q.0) =~= before.remove(q.0));
        let ghost e0 = self.emit;
        self.emit.end(rule, q, why);
        proof {
            lemma_end_placed(e0, self.emit, *q);
            Emitter::lemma_extends_ends(&e0, &self.emit);
            self.emit.lemma_records_kept(&e0, w.m);
            Emitter::lemma_extends_next(&e0, &self.emit);
            Emitter::lemma_extends_admitted(&e0, &self.emit);
            lemma_table_gone(
                e0,
                self.emit,
                before,
                SeenOutputs { served: w, links: self.links@, schema: g },
                ReqId(q.0),
            );
            assert(table_ok(
                self.emit,
                open.table(),
                SeenOutputs { served: w, links: self.links@, schema: g },
            ));
            assert(self.emit.invocations_only_admitted(w.m));
            lemma_said_less(told, self.emit.history(), g, w.sem.codecs, q.0);
            assert(open.said@ =~= told.remove(q.0));
        }
    }

    /// **Delivers** the outputs `outs` of one request in one record, in step order: its first
    /// output, or the candidates of the step rule. It uses up the places that the request holds for
    /// them: one for the delivery, and the others are given back.
    ///
    /// A request that is over takes nothing more: its outputs, whichever they are, are dropped, and
    /// the answer says that it ended.
    ///
    /// Refused, with nothing changed: outputs of two requests or records, more than the rule takes,
    /// a step that does not follow what was delivered to the request, and a feed that the rule does
    /// not allow. An output that arrives before the output of the step it follows is
    /// `NotCompleted`.
    #[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
    #[allow(clippy::result_large_err, reason = "a refusal hands the outputs back, and an output lies in the list itself")]
    pub(crate) fn deliver<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        table: &mut Outputs,
        rule: &R,
        form: &StepInputForm,
        outs: FewOwned<Readout>,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<DeliveryReport, Refused<FewOwned<Readout>>>)
        requires
            old(self).inv(old(table), rule, g, w) && *form == g.input_form,
            forall|j: int|
                0 <= j < outs@.len() ==> readout_proved(
                    SeenOutputs { served: w, links: R::links(rule.words()), schema: g },
                    #[trigger] outs@[j],
                ),
            placed_for(old(self).emitter(), out_reqs(outs@)),
        ensures
            final(self).inv(final(table), rule, g, w),
            final(self).emitter().next_id() >= old(self).emitter().next_id(),
            final(table).client_by_later_run() == old(table).client_by_later_run(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            // Late outputs of a request that is over are accepted and change nothing.
            outs@.len() > 0 && same_request_and_record(
                outs@,
                outs@[0].note.req,
                outs@[0].invocation,
            ) && !old(self).emitter().request_is_served(outs@[0].note.req) ==> {
                &&& r matches Ok(d) && d.ended && !d.kept && d.next@.len() == 0 && d.end is None
                &&& final(self).history() == old(self).history() && final(self).emitter() == old(
                    self,
                ).emitter()
                &&& final(table).table() == old(table).table()
            },
            // A live request without an output does not accept a later step's output before its
            // first one.
            outs@.len() > 0 && same_request_and_record(
                outs@,
                outs@[0].note.req,
                outs@[0].invocation,
            ) && old(self).emitter().request_is_served(outs@[0].note.req)
                && !outs@[0].note.is_first_output && !old(table).table().contains_key(
                outs@[0].note.req.0,
            ) ==> (r matches Err(e) && e.why is NotCompleted),
            match r {
                Ok(d) => {
                    &&& outs@.len() > 0 && same_request_and_record(
                        outs@,
                        outs@[0].note.req,
                        outs@[0].invocation,
                    )
                    &&& final(table).table().remove(outs@[0].note.req.0) == old(
                        table,
                    ).table().remove(outs@[0].note.req.0)
                    &&& forall|m: Multiset<ReqId>| #[trigger]
                        each_placed(old(self).emitter(), m.add(out_reqs(outs@))) ==> each_placed(
                            final(self).emitter(),
                            m,
                        )
                    &&& forall|m: Multiset<ReqId>| #[trigger]
                        places_cover(old(self).emitter(), m.add(out_reqs(outs@))) ==> places_cover(
                            final(self).emitter(),
                            m,
                        )
                    &&& d.ended == !final(self).emitter().request_is_served(outs@[0].note.req)
                    &&& request_end_recorded(
                        old(self).emitter(),
                        final(self).emitter(),
                        outs@[0].note.req,
                        d,
                    ) && next_branches_have_outputs(*final(table), outs@[0].note.req, outs@, d)
                    &&& forall|p: ReqId|
                        p != outs@[0].note.req
                            ==> #[trigger] final(self).emitter().request_is_served(p) == old(
                            self,
                        ).emitter().request_is_served(
                            p,
                        )
                    // An output of a request that continues is in the history.
                    &&& (d.ended && final(self).history() == old(self).history()) || exists|
                        s: step_rule::Delivered<S>,
                    | #[trigger]
                        old(self).history().push(s) == final(self).history() && s.req
                            == outs@[0].note.req
                },
                Err(e) => final(self).history() == old(self).history() && final(self).emitter()
                    == old(self).emitter() && final(table).table() == old(table).table() && e.back
                    == outs && not_delivered(e.why),
            },
    {
        proof {
            Emitter::lemma_extends_refl(&self.emit);
        }
        if outs.len() == 0 {
            return Err(Refused { why: CallRefusal::BadBinding, back: outs });
        }
        let q = outs[0].note.req.0;
        let invocation = outs[0].invocation;
        if !one_group(outs.as_slice(), q, invocation) {
            return Err(Refused { why: CallRefusal::BadBinding, back: outs });
        }
        assert(outs@[0].note.req == ReqId(q));
        // A client that left, or a stop, ends a request while a record still owes it outputs. They
        // arrive late, and nobody waits for them.
        if !self.emit.is_live(&ReqId(q)) {
            proof {
                lemma_gave(self.emit, self.emit, ReqId(q), outs@.len());
                lemma_outs_given(self.emit, self.emit, outs@, ReqId(q), invocation);
            }
            return Ok(DeliveryReport { kept: false, next: Few::new(), ended: true, end: None });
        }
        let ghost before = table.open@;
        let ghost (e0, outs0) = (self.emit, outs@);
        let n = outs.len();
        proof {
            lemma_placed_group(e0, outs0, ReqId(q), invocation);
        }
        match table.open.remove(&q) {
            None => {
                assert(table.open@ =~= before);
                let first = outs[0].note.is_first_output;
                if !first {
                    return Err(Refused { why: CallRefusal::NotCompleted, back: outs });
                }
                if outs.len() != 1 {
                    return Err(Refused { why: CallRefusal::BadBinding, back: outs });
                }
                let d = self.first_output(table, rule, form, outs, Ghost(g), Ghost(w));
                proof {
                    lemma_outs_given(e0, self.emit, outs0, ReqId(q), invocation);
                    lemma_gave_others(e0, self.emit, ReqId(q), 1);
                }
                Ok(d)
            },
            Some(open) => {
                let d = self.candidates(table, rule, form, outs, open, Ghost((g, w, before)))?;
                let ghost e1 = self.emit;
                proof {
                    lemma_gave_left(e0, e1, ReqId(q), 1);
                }
                let rest = n - 1;
                self.give_back(table, rule, &ReqId(q), rest, Ghost(g), Ghost(w));
                proof {
                    Emitter::lemma_extends_ends(&e1, &self.emit);
                    lemma_gave_more(e0, e1, self.emit, ReqId(q), 1, rest as nat);
                    lemma_gave_others(e0, self.emit, ReqId(q), (1 + rest) as nat);
                    Emitter::lemma_extends_trans(&e0, &e1, &self.emit);
                    lemma_outs_given(e0, self.emit, outs0, ReqId(q), invocation);
                }
                Ok(d)
            },
        }
    }

    /// Gives back `n` places of request `q`.
    fn give_back<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        open: &Outputs,
        rule: &R,
        q: &ReqId,
        n: usize,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    )
        requires
            old(self).inv(open, rule, g, w),
            old(self).emitter().request_is_served(*q) ==> old(self).emitter().reserved_places(*q)
                >= n,
        ensures
            final(self).inv(open, rule, g, w),
            final(self).history() == old(self).history(),
            final(self).emitter().next_id() >= old(self).emitter().next_id(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            final(self).emitter().request_is_served(*q) == old(self).emitter().request_is_served(
                *q,
            ),
            output_places_returned(old(self).emitter(), final(self).emitter(), *q, n as nat),
    {
        let ghost e0 = self.emit;
        let mut i: usize = 0;
        proof {
            lemma_gave(e0, e0, *q, 0);
            Emitter::lemma_extends_refl(&e0);
        }
        while i < n
            invariant
                i <= n,
                e0 == old(self).emitter(),
                self.inv(open, rule, g, w),
                self.history() == old(self).history(),
                self.emitter().next_id() >= e0.next_id(),
                self.emitter().emitter_id() == e0.emitter_id(),
                self.emitter().extends(&e0),
                self.emitter().limit() == e0.limit(),
                self.emitter().admitted() == e0.admitted(),
                self.emitter().request_is_served(*q) == e0.request_is_served(*q),
                e0.request_is_served(*q) ==> e0.reserved_places(*q) >= n,
                output_places_returned(e0, self.emitter(), *q, i as nat),
            decreases n - i,
        {
            let ghost e1 = self.emit;
            proof {
                lemma_gave_left(e0, e1, *q, i as nat);
            }
            self.release(open, rule, q, Ghost(g), Ghost(w));
            proof {
                lemma_gave_more(e0, e1, self.emit, *q, i as nat, 1);
                Emitter::lemma_extends_trans(&e0, &e1, &self.emit);
            }
            i += 1;
        }
    }

    /// Delivers a request's first output.
    fn first_output<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        table: &mut Outputs,
        rule: &R,
        form: &StepInputForm,
        outs: FewOwned<Readout>,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    ) -> (d: DeliveryReport)
        requires
            old(self).inv(old(table), rule, g, w) && *form == g.input_form,
            outs@.len() == 1,
            outs@[0].note.is_first_output,
            readout_proved(
                SeenOutputs { served: w, links: R::links(rule.words()), schema: g },
                outs@[0],
            ),
            old(self).emitter().request_is_served(outs@[0].note.req) ==> old(
                self,
            ).emitter().reserved_places(outs@[0].note.req) >= 1,
            !old(table).table().contains_key(outs@[0].note.req.0),
        ensures
            final(self).inv(final(table), rule, g, w),
            final(self).emitter().next_id() >= old(self).emitter().next_id(),
            final(table).client_by_later_run() == old(table).client_by_later_run(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            d.ended == !final(self).emitter().request_is_served(outs@[0].note.req),
            request_end_recorded(old(self).emitter(), final(self).emitter(), outs@[0].note.req, d),
            next_branches_have_outputs(*final(table), outs@[0].note.req, outs@, d),
            output_places_returned(
                old(self).emitter(),
                final(self).emitter(),
                outs@[0].note.req,
                1,
            ),
            final(table).table().remove(outs@[0].note.req.0) == old(table).table().remove(
                outs@[0].note.req.0,
            ),
            (d.ended && final(self).history() == old(self).history()) || exists|
                s: step_rule::Delivered<S>,
            | #[trigger]
                old(self).history().push(s) == final(self).history() && s.req == outs@[0].note.req,
    {
        proof {
            Emitter::lemma_extends_refl(&self.emit);
        }
        let ghost l = R::links(rule.words());
        let ghost v = SeenOutputs { served: w, links: l, schema: g };
        let ghost x = outs@[0];
        let o = outs.take(0);
        assert(o == x);
        let q = o.note.req.0;
        let ghost (e0, before) = (self.emit, table.open@);
        let ghost step = step_of(x);
        proof {
            reveal(readout_proved);
            reveal(table_ok);
            reveal(first_ok);
        }
        let sent = self.emit.deliver_input(
            rule,
            ReqId(q),
            o.out.as_ref(),
            Ghost(step),
            Ghost(o.invocation.0 as nat),
            Ghost(w),
        );
        proof {
            lemma_gave(e0, self.emit, ReqId(q), 1);
            self.emit.lemma_records_kept(&e0, w.m);
            Emitter::lemma_extends_next(&e0, &self.emit);
            Emitter::lemma_extends_admitted(&e0, &self.emit);
        }
        match sent {
            DeliveryOutcome::OutputDelivered { commit, end: ended, entry, .. } => {
                let ghost s = entry@;
                proof {
                    assert(!has_delivery(e0.history(), ReqId(q)));
                    lemma_no_delivery(e0.history(), ReqId(q));
                    lemma_ran_push(shape_of(rule), w, e0.history(), s);
                    assert(old(self).history().push(s) == self.history() && s.req == x.note.req);
                }
                tell::<S>(
                    &mut table.said,
                    q,
                    Goes::of(ended.is_none() && self.links.fed && self.links.input_first, true),
                    Some(o.note.step),
                    form,
                    &commit,
                    Ghost((e0.history(), s, g, w.sem.codecs)),
                );
                if ended.is_some() {
                    proof {
                        lemma_table(e0, self.emit, before, table.open@, v, ReqId(q), Some(s));
                    }
                    return DeliveryReport { kept: true, next: Few::new(), ended: true, end: ended };
                }
                let branch =
                    vec![OpenBranch { step: o.note.step, parents: o.note.parents, out: o.out }];
                proof {
                    lemma_push(e0.history(), s, ReqId(q));
                    lemma_open_first(e0.history(), s, v, x, branch@);
                }
                table.open.insert(q, branch);
                proof {
                    table.lemma_of_branch(ReqId(q), 0);
                    assert(table.open@.remove(q) =~= before.remove(q));
                    lemma_table(e0, self.emit, before, table.open@, v, ReqId(q), Some(s));
                }
                DeliveryReport {
                    kept: true,
                    next: Few::one(Branch { candidate: 0, row: o.batch_index }),
                    ended: false,
                    end: None,
                }
            },
            DeliveryOutcome::Wait(_) => {
                proof {
                    assert(false);
                }
                DeliveryReport { kept: false, next: Few::new(), ended: true, end: None }
            },
            DeliveryOutcome::RequestNotServed => {
                proof {
                    lemma_table(e0, self.emit, before, table.open@, v, ReqId(q), None);
                    assert(self.history() == old(self).history());
                }
                DeliveryReport { kept: false, next: Few::new(), ended: true, end: None }
            },
            DeliveryOutcome::Left => {
                proof {
                    lemma_table(e0, self.emit, before, table.open@, v, ReqId(q), None);
                    assert(self.history() == old(self).history());
                }
                DeliveryReport {
                    kept: false,
                    next: Few::new(),
                    ended: true,
                    end: Some(End::Cancelled),
                }
            },
            DeliveryOutcome::RequestFaulted => {
                proof {
                    lemma_table(e0, self.emit, before, table.open@, v, ReqId(q), None);
                    assert(self.history() == old(self).history());
                }
                DeliveryReport { kept: false, next: Few::new(), ended: true, end: Some(End::Fault) }
            },
        }
    }

    /// Delivers the candidates of a request that had its first output. `open` is its entry, taken
    /// out of the table `gw.2`.
    #[allow(clippy::result_large_err, reason = "a refusal hands the outputs back, and an output lies in the list itself")]
    fn candidates<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        table: &mut Outputs,
        rule: &R,
        form: &StepInputForm,
        outs: FewOwned<Readout>,
        open: Vec<OpenBranch>,
        Ghost(gw): Ghost<(StepSchema, Served, Map<u64, Vec<OpenBranch>>)>,
    ) -> (r: Result<DeliveryReport, Refused<FewOwned<Readout>>>)
        requires
            old(self).emit.inv(rule),
            old(self).links@ == R::links(rule.words()),
            old(self).ix.of_links(gw.0, old(self).links@),
            old(self).emit.invocations_only_admitted(gw.1.m),
            rule.log_ok(gw.1, old(self).emit.history()),
            steps_owned(gw.1.m, old(self).emit.history()),
            history_ran(gw.1, old(self).links@.output, old(self).emit.history()),
            table_ok(
                old(self).emit,
                gw.2,
                SeenOutputs { served: gw.1, links: old(self).links@, schema: gw.0 },
            ),
            outs@.len() > 0,
            same_request_and_record(outs@, outs@[0].note.req, outs@[0].invocation),
            gw.2.contains_key(outs@[0].note.req.0) && gw.2[outs@[0].note.req.0] == open,
            old(table).table() == gw.2.remove(outs@[0].note.req.0),
            said_ok(old(table).said(), old(self).emit.history(), gw.0, gw.1.sem.codecs) && *form
                == gw.0.input_form,
            forall|j: int|
                0 <= j < outs@.len() ==> readout_proved(
                    SeenOutputs { served: gw.1, links: R::links(rule.words()), schema: gw.0 },
                    #[trigger] outs@[j],
                ),
            old(self).emitter().request_is_served(outs@[0].note.req) ==> old(
                self,
            ).emitter().reserved_places(outs@[0].note.req) >= 1,
        ensures
            final(self).inv(final(table), rule, gw.0, gw.1),
            final(table).client_by_later_run() == old(table).client_by_later_run(),
            final(self).emitter().next_id() >= old(self).emitter().next_id(),
            final(self).emitter().extends(&old(self).emitter()),
            final(self).emitter().emitter_id() == old(self).emitter().emitter_id(),
            final(self).emitter().limit() == old(self).emitter().limit(),
            final(self).emitter().admitted() == old(self).emitter().admitted(),
            match r {
                Ok(d) => {
                    &&& d.ended == !final(self).emitter().request_is_served(outs@[0].note.req)
                    &&& request_end_recorded(
                        old(self).emitter(),
                        final(self).emitter(),
                        outs@[0].note.req,
                        d,
                    ) && next_branches_have_outputs(*final(table), outs@[0].note.req, outs@, d)
                    &&& output_places_returned(
                        old(self).emitter(),
                        final(self).emitter(),
                        outs@[0].note.req,
                        1,
                    )
                    &&& final(table).table().remove(outs@[0].note.req.0) == gw.2.remove(
                        outs@[0].note.req.0,
                    )
                    // An output of a request that continues is in the history.
                    &&& (d.ended && final(self).history() == old(self).history()) || exists|
                        s: step_rule::Delivered<S>,
                    | #[trigger]
                        old(self).history().push(s) == final(self).history() && s.req
                            == outs@[0].note.req
                },
                Err(e) => final(self).history() == old(self).history() && final(self).emitter()
                    == old(self).emitter() && final(table).table() == gw.2 && e.back == outs
                    && not_delivered(e.why),
            },
    {
        proof {
            Emitter::lemma_extends_refl(&self.emit);
        }
        let ghost (g, w, before) = gw;

        let q = outs[0].note.req.0;
        let invocation = outs[0].invocation;
        let ghost l = self.links@;
        let ghost v = SeenOutputs { served: w, links: l, schema: g };
        let ghost (e0, h) = (self.emit, self.emit.history());
        proof {
            assert(ReqId(q) == outs@[0].note.req);
            assert(all_open(h, v, ReqId(q), open@) && has_delivery(h, ReqId(q))
                && e0.request_is_served(ReqId(q))) by {
                reveal(table_ok);
            }
        }
        let why = match gather(&self.ix, open.as_slice(), outs.as_slice()) {
            Err(why) => why,
            Ok(x) => match self.checked(
                rule,
                &x,
                outs.as_slice(),
                Ghost((v, h, invocation.0 as nat, open@)),
            ) {
                Err(why) => why,
                Ok(c) => {
                    let sent = self.emit.deliver(rule, c, Ghost(invocation.0 as nat), Ghost(w));
                    proof {
                        lemma_gave(e0, self.emit, ReqId(q), 1);
                        self.emit.lemma_records_kept(&e0, w.m);
                        Emitter::lemma_extends_next(&e0, &self.emit);
                        Emitter::lemma_extends_admitted(&e0, &self.emit);
                    }
                    match sent {
                        DeliveryOutcome::OutputDelivered {
                            commit,
                            end: ended,
                            entry,
                            gated_candidates: kept,
                            next_branches: next,
                        } => {
                            let ghost s = entry@;
                            let last = last_kept::<S>(
                                kept.as_slice(),
                                outs.as_slice(),
                                Ghost((shape_of(rule), w, h, s)),
                            );
                            proof {
                                lemma_push(h, s, ReqId(q));
                                lemma_ran_push(shape_of(rule), w, h, s);
                                assert(old(self).history().push(s) == self.history() && s.req
                                    == outs@[0].note.req);
                                reveal(step_rule::delivered::<()>);
                            }
                            let d = DeliveryReport {
                                kept: !kept.as_slice().is_empty(),
                                next,
                                ended: ended.is_some(),
                                end: ended,
                            };
                            tell::<S>(
                                &mut table.said,
                                q,
                                Goes::of(
                                    !d.ended && self.links.fed && self.links.input_first,
                                    false,
                                ),
                                last,
                                form,
                                &commit,
                                Ghost((h, s, g, w.sem.codecs)),
                            );
                            self.store_next_branches(
                                table,
                                &d,
                                kept.as_slice(),
                                outs,
                                open,
                                Ghost((before, e0, s, v)),
                            );
                            assert(table.table().remove(outs@[0].note.req.0) == before.remove(
                                outs@[0].note.req.0,
                            ));
                            return Ok(d);
                        },
                        DeliveryOutcome::Wait(_) => {
                            proof {
                                assert(false);
                            }
                            return Ok(
                                DeliveryReport {
                                    kept: false,
                                    next: Few::new(),
                                    ended: true,
                                    end: None,
                                },
                            );
                        },
                        DeliveryOutcome::RequestNotServed => {
                            proof {
                                assert(false);
                            }
                            return Ok(
                                DeliveryReport {
                                    kept: false,
                                    next: Few::new(),
                                    ended: true,
                                    end: None,
                                },
                            );
                        },
                        DeliveryOutcome::Left => {
                            forget::<S>(table, q, Ghost((h, g, w.sem.codecs)));
                            proof {
                                lemma_table_gone(e0, self.emit, before, v, ReqId(q));
                                assert(before.remove(q).remove(q) =~= before.remove(q));
                            }
                            return Ok(
                                DeliveryReport {
                                    kept: false,
                                    next: Few::new(),
                                    ended: true,
                                    end: Some(End::Cancelled),
                                },
                            );
                        },
                        DeliveryOutcome::RequestFaulted => {
                            forget::<S>(table, q, Ghost((h, g, w.sem.codecs)));
                            proof {
                                lemma_table_gone(e0, self.emit, before, v, ReqId(q));
                                assert(before.remove(q).remove(q) =~= before.remove(q));
                            }
                            return Ok(
                                DeliveryReport {
                                    kept: false,
                                    next: Few::new(),
                                    ended: true,
                                    end: Some(End::Fault),
                                },
                            );
                        },
                    }
                },
            },
        };
        reinsert_open_branches(table, q, open, Ghost(before));
        Err(Refused { why, back: outs })
    }

    /// The candidates of the outputs `outs`, from the gathered lists `x`, checked against the
    /// rule's width and its words. `gh`: what was seen, the history, the record and the request's
    /// open branches.
    fn checked<'c, O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        x: &'c Lists<'c>,
        outs: &[Readout],
        Ghost(gh): Ghost<(SeenOutputs, Deliveries<S>, nat, Seq<OpenBranch>)>,
    ) -> (r: Result<Candidates<'c>, CallRefusal>)
        requires
            self.links@ == R::links(rule.words()),
            gh.0.links == self.links@,
            self.ix.of_links(gh.0.schema, self.links@),
            outs@.len() > 0,
            gathered(self.ix, gh.3, outs@, *x, outs@.len() as int),
            all_open(gh.1, gh.0, outs@[0].note.req, gh.3),
            forall|j: int| 0 <= j < outs@.len() ==> readout_proved(gh.0, #[trigger] outs@[j]),
            same_request_and_record(outs@, outs@[0].note.req, InvocationId(gh.2 as u64)),
            gh.2 <= u64::MAX,
        ensures
            r matches Ok(c) ==> {
                &&& candidates_ok(rule, gh.0.served, gh.1, gh.2, c@)
                &&& c@.wf()
                &&& c@.req == outs@[0].note.req
                &&& c@.steps == Seq::new(outs@.len(), |j: int| step_of(outs@[j]))
                &&& c@.outs.len() == outs@.len()
                &&& forall|j: int| 0 <= j < outs@.len() ==> #[trigger] c@.outs[j] == outs@[j].out@
            },
            r matches Err(why) ==> not_delivered(why),
    {
        let ghost (v, h, record, open) = gh;
        let ghost l = self.links@;
        let q = outs[0].note.req.0;
        let fed = if self.links.fed {
            Some(x.fed.as_slice())
        } else {
            None
        };
        let steps = Ghost(Seq::new(outs@.len(), |j: int| step_of(outs@[j])));
        let c = Candidates {
            req: ReqId(q),
            last: x.last.as_slice(),
            up: x.predecessors.as_slice(),
            fed,
            outs: x.outs.as_slice(),
            rows: x.batch_indices.as_slice(),
            steps,
        };
        proof {
            lemma_gathered(v, h, self.ix, open, outs@, *x);
            assert(c@ == cands(outs@, *x, l.fed));
        }
        let allowed = match fed {
            Some(f) => rule.feed_check(c.last, c.up, f),
            None => true,
        };
        if outs.len() > rule.width_exec() as usize {
            Err(CallRefusal::OutOfRange)
        } else if !allowed {
            Err(CallRefusal::TokensDiffer)
        } else {
            let ghost cv = c@;
            proof {
                lemma_held_candidates(rule, v, h, record, outs@, cv);
            }
            Ok(c)
        }
    }

    /// After the emitter took a request's candidates and logged entry `gh.2`, sets what the request
    /// continues from, given the kept outputs `kept` (`goes_on`), unless it ended. The table stays
    /// right. `gh.0`: the table before; `gh.1`: the emitter before.
    fn store_next_branches(
        &self,
        table: &mut Outputs,
        d: &DeliveryReport,
        kept: &[u32],
        outs: FewOwned<Readout>,
        open: Vec<OpenBranch>,
        Ghost(gh): Ghost<BranchStoreContext<S, W>>,
    )
        requires
            outs@.len() > 0,
            gh.2.req == outs@[0].note.req,
            table_ok(gh.1, gh.0, gh.3),
            others_same(gh.1, self.emit, outs@[0].note.req, Some(gh.2)),
            old(table).open@ == gh.0.remove(outs@[0].note.req.0),
            self.emit.request_is_served(outs@[0].note.req) == !d.ended,
            has_delivery(self.emit.history(), outs@[0].note.req),
            all_open(gh.1.history(), gh.3, gh.2.req, open@),
            forall|j: int|
                0 <= j < outs@.len() ==> readout_proved(gh.3, #[trigger] outs@[j])
                    && outs@[j].note.req == gh.2.req,
            !d.ended ==> !gh.2.stopped(),
            d.kept == (kept@.len() > 0),
            !d.ended ==> (gh.2.judged matches Some(x) && x.through == kept@ && x.advance.next
                == d.next@ && x.c.wf() && step_rule::selection_ok(x.c, x.advance) && x.c.steps
                == Seq::new(outs@.len(), |j: int| step_of(outs@[j])) && x.c.outs.len()
                == outs@.len() && forall|j: int|
                0 <= j < outs@.len() ==> #[trigger] x.c.outs[j] == outs@[j].out@),
        ensures
            table_ok(self.emit, final(table).open@, gh.3),
            final(table).open@.remove(outs@[0].note.req.0) == gh.0.remove(outs@[0].note.req.0),
            next_branches_have_outputs(*final(table), outs@[0].note.req, outs@, *d),
            final(table).client_by_later_run() == old(table).client_by_later_run()
                && final(table).said() == old(table).said(),
    {
        let ghost (before, e0, s, v) = gh;
        let q = outs[0].note.req.0;
        proof {
            assert(ReqId(q) == outs@[0].note.req);
        }
        if !d.ended {
            let mine = goes_on::<S>(
                outs,
                open,
                kept,
                d.next.as_slice(),
                Ghost((e0.history(), s)),
                Ghost(v),
            );
            table.open.insert(q, mine);
            proof {
                assert(table.table()[q] == mine);
                assert forall|i: int| d.kept && 0 <= i < d.next@.len() implies (
                #[trigger] d.next@[i]).candidate < outs@.len() && table.of_step(
                    ReqId(q),
                    StepId(outs@[d.next@[i].candidate as int].note.step as nat),
                ) is Some by {
                    assert(mine@[i].step == outs@[d.next@[i].candidate as int].note.step);
                    table.lemma_of_branch(ReqId(q), i);
                }
            }
        }
        proof {
            assert(table.open@.remove(q) =~= before.remove(q));
            lemma_table(e0, self.emit, before, table.open@, v, ReqId(q), Some(s));
        }
    }
}

/// Puts a request's entry back after a refused delivery, so that the table is as it was.
fn reinsert_open_branches(
    table: &mut Outputs,
    q: u64,
    open: Vec<OpenBranch>,
    Ghost(before): Ghost<Map<u64, Vec<OpenBranch>>>,
)
    requires
        before.contains_key(q) && before[q] == open,
        old(table).open@ == before.remove(q),
    ensures
        final(table).open@ == before,
        final(table).client_by_later_run() == old(table).client_by_later_run()
            && final(table).said() == old(table).said(),
{
    table.open.insert(q, open);
    assert(table.open@ =~= before);
}

/// The last step that the entry `z.3` kept, given the places `kept` among the record's outputs.
fn last_kept<S>(
    kept: &[u32],
    outs: &[Readout],
    Ghost(z): Ghost<(step_rule::RuleShape, Served, Deliveries<S>, step_rule::Delivered<S>)>,
) -> (n: Option<usize>)
    requires
        step_rule::delivered(z.0, z.1, z.2, z.3),
        z.3.judged matches Some(x) && x.through == kept@ && x.c.steps == Seq::new(
            outs@.len(),
            |j: int| step_of(outs@[j]),
        ),
    ensures
        z.3.commit.steps.len() == z.3.commit.outs.len(),
        match n {
            Some(n) => z.3.commit.steps.len() > 0 && z.3.commit.steps.last() == StepId(n as nat),
            None => z.3.commit.steps.len() == 0,
        },
{
    proof {
        reveal(step_rule::delivered);
        reveal(step_rule::gated);
        reveal(step_rule::selection_ok);
        reveal(step_rule::GhostCandidates::wf);
    }
    if kept.is_empty() {
        return None;
    }
    let j = kept[kept.len() - 1] as usize;
    assert(kept@.contains(kept@[kept@.len() - 1]));
    assert(j < outs@.len());
    assert(z.3.commit.steps.last() == step_of(outs@[j as int]));
    Some(outs[j].note.step)
}

/// Drops the delivered tokens that were kept for request `q`, which is over.
fn forget<S>(table: &mut Outputs, q: u64, Ghost(z): Ghost<(Deliveries<S>, StepSchema, CodecEnv)>)
    requires
        said_ok(old(table).said(), z.0, z.1, z.2),
    ensures
        said_ok(final(table).said(), z.0, z.1, z.2) && final(table).open@ == old(table).open@
            && final(table).client_by_later_run() == old(table).client_by_later_run(),
{
    proof {
        lemma_said_less(table.said@, z.0, z.1, z.2, q);
    }
    let ghost told = table.said@;
    let _ = table.said.remove(&q);
    assert(table.said@ =~= told.remove(q));
}

/// The candidates' facts, in the form that the emitter requires.
proof fn lemma_held_candidates<O: OpList, R: StepRule<O>>(
    rule: &R,
    v: SeenOutputs,
    h: Deliveries<R::ReqState>,
    record: nat,
    outs: Seq<Readout>,
    c: step_rule::GhostCandidates,
)
    requires
        v.links == R::links(rule.words()),
        c.wf(),
        1 <= c.len() <= rule.width(),
        c.len() == outs.len(),
        c.steps == Seq::new(outs.len(), |j: int| step_of(outs[j])),
        forall|j: int| 0 <= j < outs.len() ==> #[trigger] c.outs[j] == outs[j].out@,
        c.req == outs[0].note.req,
        c.fed matches Some(f) ==> rule.feed_ok(c.last, c.up, f),
        step_rule::linked(v.served.r.step_graph, v.links, h, c),
        step_rule::fed_ok(v.served.sem, v.served.r, v.links, c),
        same_request_and_record(outs, c.req, InvocationId(record as u64)),
        record <= u64::MAX,
        forall|j: int| 0 <= j < outs.len() ==> readout_proved(v, #[trigger] outs[j]),
    ensures
        candidates_ok(rule, v.served, h, record, c),
{
    reveal(readout_proved);
    assert(readout_proved(v, outs[0]));
    assert forall|j: int| 0 <= j < c.len() implies coral_spec::execution::run::in_invocation(
        v.served.r,
        record as int,
        #[trigger] c.steps[j],
    ) && step_rule::emitted_at(
        v.served.sem,
        v.served.r,
        record,
        c.steps[j],
        v.links.output,
        c.outs[j],
    ) && v.served.m[c.req].own.contains(c.steps[j]) by {
        assert(readout_proved(v, outs[j]));
        assert(c.outs[j] == outs[j].out@);
    }
    reveal(candidates_ok);
}

/// Whether all outputs are of request `q` and plan invocation `invocation`.
fn one_group(outs: &[Readout], q: u64, invocation: InvocationId) -> (ok: bool)
    ensures
        ok == same_request_and_record(outs@, ReqId(q), invocation),
{
    let mut j: usize = 0;
    while j < outs.len()
        invariant
            j <= outs@.len(),
            forall|i: int|
                0 <= i < j ==> (#[trigger] outs@[i]).note.req == ReqId(q) && outs@[i].invocation
                    == invocation,
        decreases outs@.len() - j,
    {
        if outs[j].note.req.0 != q || outs[j].invocation.0 != invocation.0 {
            return false;
        }
        j += 1;
    }
    true
}

/// A copy of a list of numbers.
fn numbers_again(p: &Few<Option<usize>>) -> (c: Few<Option<usize>>)
    ensures
        c@ == p@,
{
    let of = p.as_slice();
    let mut c: Few<Option<usize>> = Few::new();
    let mut k: usize = 0;
    while k < of.len()
        invariant
            of@ == p@ && k <= of@.len() && c@ =~= of@.take(k as int),
        decreases of@.len() - k,
    {
        c.push(of[k]);
        k += 1;
    }
    assert(c@ =~= p@);
    c
}

/// What the request of `outs` may continue from after entry `s`, which did not end it: the branches
/// that the rule named, or `open` unchanged if no step was kept.
fn goes_on<S>(
    outs: FewOwned<Readout>,
    open: Vec<OpenBranch>,
    kept: &[u32],
    next: &[Branch],
    Ghost(hs): Ghost<(Deliveries<S>, step_rule::Delivered<S>)>,
    Ghost(v): Ghost<SeenOutputs>,
) -> (b: Vec<OpenBranch>)
    requires
        all_open(hs.0, v, hs.1.req, open@),
        forall|j: int|
            0 <= j < outs@.len() ==> readout_proved(v, #[trigger] outs@[j]) && outs@[j].note.req
                == hs.1.req,
        !hs.1.stopped(),
        hs.1.judged matches Some(x) && x.through == kept@ && x.advance.next == next@ && x.c.wf()
            && step_rule::selection_ok(x.c, x.advance) && x.c.steps == Seq::new(
            outs@.len(),
            |j: int| step_of(outs@[j]),
        ) && x.c.outs.len() == outs@.len() && forall|j: int|
            0 <= j < outs@.len() ==> #[trigger] x.c.outs[j] == outs@[j].out@,
    ensures
        all_open(hs.0.push(hs.1), v, hs.1.req, b@),
        kept@.len() > 0 ==> b@.len() == next@.len() && forall|i: int|
            0 <= i < next@.len() ==> (#[trigger] next@[i]).candidate < outs@.len() && b@[i].step
                == outs@[next@[i].candidate as int].note.step,
{
    let ghost (h, s) = hs;
    let ghost w = v.served;
    proof {
        reveal(step_rule::selection_ok);
        reveal(step_rule::GhostCandidates::wf);
    }
    let same_as_before = kept.is_empty();
    if same_as_before {
        proof {
            assert(steps_in(w.r.step_graph, s)) by {
                reveal(readout_proved);
                assert forall|j: int| 0 <= j < outs@.len() implies (
                #[trigger] s.judged->0.c.steps[j]).0 < w.r.step_graph.steps.len() by {
                    assert(readout_proved(v, outs@[j]));
                }
            }
            lemma_open_kept(h, s, v, s.req, open@);
        }
        return open;
    }
    let ghost outs0 = outs@;
    let b = if next.len() == 1 {
        moved(outs, open, next[0].candidate as usize)
    } else {
        branches(outs.as_slice(), next)
    };
    proof {
        lemma_open_next(h, s, v, outs0, next@, b@);
    }
    b
}

/// The one branch that a request continues from, output `j`, moved and not copied. The list `open`
/// of the earlier branches is reused.
fn moved(outs: FewOwned<Readout>, open: Vec<OpenBranch>, j: usize) -> (b: Vec<OpenBranch>)
    requires
        j < outs@.len(),
    ensures
        b@.len() == 1,
        b@[0].step == outs@[j as int].note.step && b@[0].parents@ == outs@[j as int].note.parents@
            && b@[0].out@ == outs@[j as int].out@,
{
    let mut b = open;
    let o = outs.take(j);
    b.clear();
    b.push(OpenBranch { step: o.note.step, parents: o.note.parents, out: o.out });
    b
}

/// What a request may continue from after a delivery: the branches that the rule named, each a
/// copy, since two may name one output.
fn branches(outs: &[Readout], next: &[Branch]) -> (b: Vec<OpenBranch>)
    requires
        forall|i: int| 0 <= i < next@.len() ==> (#[trigger] next@[i]).candidate < outs@.len(),
    ensures
        b@.len() == next@.len(),
        forall|i: int|
            0 <= i < b@.len() ==> (#[trigger] b@[i]).step
                == outs@[next@[i].candidate as int].note.step && b@[i].parents@
                == outs@[next@[i].candidate as int].note.parents@ && b@[i].out@
                == outs@[next@[i].candidate as int].out@,
{
    let mut b: Vec<OpenBranch> = Vec::new();
    let mut i: usize = 0;
    while i < next.len()
        invariant
            i <= next@.len(),
            b@.len() == i,
            forall|i: int| 0 <= i < next@.len() ==> (#[trigger] next@[i]).candidate < outs@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] b@[k]).step == outs@[next@[k].candidate as int].note.step
                    && b@[k].parents@ == outs@[next@[k].candidate as int].note.parents@
                    && b@[k].out@ == outs@[next@[k].candidate as int].out@,
        decreases next@.len() - i,
    {
        assert(next@[i as int].candidate < outs@.len());
        let o = &outs[next[i].candidate as usize];
        b.push(
            OpenBranch {
                step: o.note.step,
                parents: numbers_again(&o.note.parents),
                out: o.out.again(),
            },
        );
        i += 1;
    }
    b
}

} // verus!
