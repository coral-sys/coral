//! **The clauses of one run of the state after a request was preempted** (`steps::preemption`). No
//! step was added, so with one more later run noted after all that the request has kept, the
//! stitched run is the same as before. The clauses about the outputs and the delivery hold by that
//! equation, and each later run is right. All other clauses read nothing of the later runs, and
//! hold as after every call that submits nothing.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::{
    handed::lemma_delivery_later,
    host_quiet::lemma_quiet_sources,
    learned_kept::lemma_learned_turn,
    names::lemma_quiet_names,
    path::lemma_path_of_run,
    records::lemma_quiet_records,
    records_upload::past::lemma_turn_kept,
    requests::{lemma_quiet_requests, lemma_quiet_run},
    slots::lemma_slots_of_run,
    stitched::{lemma_outputs_same, lemma_runs_placed, lemma_stitched_on, same_graph},
    written::lemma_quiet_goes_on,
};
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{
    preemption::preempt_out,
    preemption_state::lemma_preempt_quiet,
    quiet::{quiet_beside, same_steps_run},
    submit::run_later,
};
use super::preemption::Preemption;
use super::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    leaves_given::leaf_ground,
    path::calls::given::{lemma_hosts_later, lemma_later_parts},
    readouts::emit::lemma_emitted_later,
    request_table::{lemma_own_line, lemma_table_drawn},
    steps_took::steps_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{lemma_fed_one_edge, links_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    resumption::{
        preemption::{behind_kept, kept_noted, lemma_preempt_noted},
        request_inputs::lemma_stitched_row,
        is_later, later_of, later_right, steps_placed, stitched,
    },
    lemma_chain_extends,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{outputs_kept, records_extend, run_extends, steps_kept};
use coral_spec::model::graph::StepId;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_chain, input_tokens};
use vstd::prelude::*;

verus! {

/// The chain of request `c`'s first output step is as long as its input.
proof fn lemma_first_place<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, c: ReqId)
    requires
        s.state_holds() && s.run_holds(w) && may_resume(s.links()),
        w.m.contains_key(c),
    ensures
        input_chain(w.r, s.links(), StepId(w.m[c].first_out)).len() == input_tokens(
            w.m[c].input,
        ).len(),
{
    let (h, l, rule) = (s.handle, s.links(), s.path.startup().step_rule());
    let (a, f) = (h.steps(), StepId(w.m[c].first_out));
    assert(h.inv() && schema_links(a.schema()) == step_graph_links(l) && leaf_ground(
        s.path.startup().served().d(),
        l,
    )) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    h.lemma_steps();
    a.lemma_lines();
    lemma_runs_placed::<P, L, R, F, B, K, W>(s, w);
    assert(requests_right(a, w, rule)) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(requests_right);
    reveal(steps_right);
    assert(w.m[c].own.contains(f)) by {
        reveal(steps_placed);
    }
    lemma_own_line(w, l, a.requests(), c, f);
    a.lemma_input_chain(l, c);
    lemma_chain_extends(w.r.step_graph, a.step_graph(), l.input_edge, f);
}

/// **Client `c` is preempted after all that it has kept**, for the run with the number `p`, which
/// nobody has. The stitched run is the same, and each later run is right.
proof fn lemma_one_run_more<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, c: ReqId, p: ReqId)
    requires
        s.state_holds() && s.run_holds(w),
        may_resume(s.links()) && s.live(c) && outputs_kept(s.history(), c).len() > 0,
        s.delivery.emitter().next_id() <= p.0,
    ensures
        ({
            let (l, a, x) = (
                s.links(),
                s.later(),
                behind_kept(w, s.links(), s.later(), s.history(), c, p),
            );
            let b = a.insert(c, later_of(a, c).push(x));
            &&& stitched(w, l, b) == s.stitched(w) && later_right(w, l, b) && kept_noted(
                b,
                s.history(),
            )
            &&& x.before.last() == steps_kept(s.history(), c).last() && steps_kept(
                s.history(),
                c,
            ).len() == x.outs.len()
        }),
{
    let (h, l, a, e, rule) = (
        s.handle,
        s.links(),
        s.later(),
        s.delivery.emitter(),
        s.path.startup().step_rule(),
    );
    let z = s.stitched(w);
    assert(h.inv() && h.rule() == rule && leaf_ground(s.path.startup().served().d(), l)
        && requests_admitted(e, h, a)) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(runs_right(
        s.runs,
        h.outputs().client_by_later_run(),
        may_resume(l),
        e.submitted(),
        e.next_id(),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    assert(s.delivery.inv(&h.outputs(), &h.rule(), h.steps().schema(), z) && requests_right(
        h.steps(),
        w,
        rule,
    )) by {
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
    }
    assert(kept_noted(a, s.history())) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_runs_placed::<P, L, R, F, B, K, W>(s, w);
    assert(links_ok(s.path.startup().served().d().reference_graph, l)) by {
        reveal(leaf_ground);
    }
    lemma_fed_one_edge(s.path.startup().served().d().reference_graph, l);
    s.delivery.lemma_emit::<L::Ops, R>(&h.outputs(), &h.rule(), h.steps().schema(), z);
    s.delivery.lemma_kept::<L::Ops, R>(&h.outputs(), &h.rule(), h.steps().schema(), z, c);
    assert(steps_kept(s.history(), c).len() == outputs_kept(s.history(), c).len()) by {
        reveal(coral_spec::serving::session::chain_ok);
    }
    // `c` has an entry, since it kept an output.
    assert(z.m.contains_key(c)) by {
        if forall|i: int| 0 <= i < s.history().len() ==> (#[trigger] s.history()[i]).req != c {
            coral_runtime_plugin::plugin::step_rule::lemma_none_kept(s.history(), c);
        }
    }
    lemma_stitched_row(w, l, a, c);
    e.lemma_live_admitted::<L::Ops, R>(&h.rule(), c);
    h.lemma_steps();
    h.steps().lemma_ids_below();
    // No request has the new number.
    assert(!w.m.contains_key(p)) by {
        reveal(requests_right);
        reveal(steps_right);
        reveal(requests_admitted);
        lemma_table_drawn(w, l, h.steps().requests());
    }
    assert(!is_later(a, p) && later_of(a, p).len() == 0) by {
        reveal(is_later);
        reveal(runs_right);
        reveal(requests_admitted);
    }
    lemma_first_place::<P, L, R, F, B, K, W>(s, w, c);
    lemma_preempt_noted(w, l, h.rule().valid_set(), a, s.history(), c, p);
}

/// The outputs that were written down are the old ones, under the same records.
proof fn lemma_preempt_emitted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.turned() && preempt_out(t, a) && quiet_beside(t),
        same_steps_run(t.w, t.w2) && run_later(t.w, t.w2),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
{
    let (h, h2, c) = (t.old.session(), t.new.session(), t.old.reads.collected());
    assert(t.new.reads == t.old.reads && t.new.path == t.old.path && t.new.kinds == t.old.kinds)
        by {
        reveal(preempt_out);
    }
    assert(emitted_right(h, t.w, c)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    reveal(quiet_beside);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    lemma_hosts_later(t.old.path.view(), t.new.path.view());
    assert(h.kinds.is_prefix_of(h2.kinds));
    reveal(same_steps_run);
    reveal(run_later);
    reveal(run_extends);
    reveal(records_extend);
    lemma_emitted_later(h, h2, t.w, t.w2, c, c);
}

/// What is said of the stitched run still holds: it is the old one, and so are the readouts and
/// what the delivery keeps of the clients.
proof fn lemma_preempt_stitched<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.turned() && preempt_out(t, a) && quiet_beside(t),
        same_steps_run(t.w, t.w2) && run_later(t.w, t.w2),
        outputs_kept(t.old.history(), a.c).len() > 0,
    ensures
        outputs_right(t.new.reads, t.seen()),
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
        later_right(t.w2, t.new.links(), t.new.later()),
{
    let (old, new, w, w2, l, g) = (
        t.old,
        t.new,
        t.w,
        t.w2,
        t.old.links(),
        t.old.handle.steps().schema(),
    );
    let z = old.stitched(w);
    assert(old.state_holds() && old.run_holds(w));
    assert(new.links() == l && new.reads == old.reads && new.handle.steps().schema() == g
        && may_resume(l) && old.live(a.c) && a.x.run.0 == old.delivery.emitter().next_id()) by {
        reveal(preempt_out);
        reveal(quiet_beside);
    }
    lemma_one_run_more::<P, L, R, F, B, K, W>(old, w, a.c, a.x.run);
    assert(a.x == behind_kept(w, l, old.later(), old.history(), a.c, a.x.run) && new.later()
        == old.later().insert(a.c, later_of(old.later(), a.c).push(a.x))) by {
        reveal(preempt_out);
    }
    assert(new.stitched(w) == z && later_right(w, l, new.later()));
    lemma_runs_placed::<P, L, R, F, B, K, W>(old, w);
    assert(same_graph(w, w2) && w2.r.invocations.len() == w.r.invocations.len()) by {
        reveal(same_steps_run);
    }
    lemma_stitched_on(w, w2, l, new.later());
    let v = SeenOutputs { served: z, links: l, schema: g };
    assert(outputs_right(old.reads, v)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_outputs_same(old.reads, v, new.stitched(w2));
    assert(delivery_right(new.delivery, new.handle, z)) by {
        reveal(preempt_out);
        reveal(delivery_right);
    }
    lemma_delivery_later::<L::Ops, R, W>(new.delivery, new.handle, z, new.stitched(w2));
}

/// **Every clause of a run holds after it.**
pub(super) proof fn lemma_preempt_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.turned() && preempt_out(t, a) && t.new.state_holds(),
    ensures
        t.new.run_holds(t.w2),
{
    let (new, w2) = (t.new, t.w2);
    let (p, d) = (new.path.view(), new.path.startup().served().d());
    lemma_preempt_quiet::<P, L, R, F, B, K, W>(t, a);
    assert(t.old.reads.emitted().is_prefix_of(new.reads.emitted())) by {
        reveal(preempt_out);
    }
    // Something was delivered to the client, so its request kept an output.
    assert(outputs_kept(t.old.history(), a.c).len() > 0) by {
        lemma_preempt_delivered::<P, L, R, F, B, K, W>(t, a);
    }
    assert(path_state(p, d) && w2.d == d && is_run_of_path(p, w2.d, w2.r)) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
    }
    lemma_path_of_run::<B, K>(p, w2.d, w2.r);
    lemma_quiet_run::<P, L, R, F, B, K, W>(t);
    lemma_preempt_emitted::<P, L, R, F, B, K, W>(t, a);
    lemma_preempt_stitched::<P, L, R, F, B, K, W>(t, a);
    lemma_quiet_requests::<P, L, R, F, B, K, W>(t);
    lemma_quiet_records::<P, L, R, F, B, K, W>(t);
    assert(path_later(t.old.path.view(), p) && p.lists.2 == t.old.path.view().lists.2 && w2.d
        == t.w.d) by {
        reveal(quiet_beside);
        reveal(same_steps_run);
    }
    lemma_learned_turn::<P, L, R, F, B, K, W>(t);
    lemma_quiet_goes_on::<P, L, R, F, B, K, W>(t);
    lemma_turn_kept::<P, L, R, F, B, K, W>(t);
    lemma_quiet_names::<P, L, R, F, B, K, W>(t);
    lemma_slots_of_run::<P, L, R, F, B, K, W>(new, w2);
    lemma_quiet_sources::<P, L, R, F, B, K, W>(t);
    assert(new.run_holds(w2)) by {
        reveal(ExecutionState::run_holds);
    }
}

/// What the engine keeps of the client's tokens is not empty, so its request kept an output.
proof fn lemma_preempt_delivered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.before() && preempt_out(t, a),
    ensures
        outputs_kept(t.old.history(), a.c).len() > 0,
{
    let (h, z) = (t.old.handle, t.old.stitched(t.w));
    assert(t.old.run_holds(t.w));
    assert(t.old.delivery.inv(&h.outputs(), &h.rule(), h.steps().schema(), z)) by {
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
    }
    reveal(preempt_out);
    t.old.delivery.lemma_delivered_tokens_kept::<L::Ops, R>(
        &h.outputs(),
        &h.rule(),
        h.steps().schema(),
        z,
        a.c,
    );
}

} // verus!
