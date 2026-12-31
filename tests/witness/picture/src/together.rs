//! **One run with a picture of which all that the claim assumes holds** (`lemma_picture_together`),
//! and in it a token that rests on the picture. The trace and the run are written out in full;
//! nothing is taken as given.
use crate::{
    arrive::*, data::*, fits::*, picture::*, rows::*, run::*, seal::*, session::*, steps::*,
    units::*,
};
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::*;
use coral_spec::serving::request::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{names_honest, sources_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::graph_fits;
#[cfg(verus_keep_ghost)]
use coral_witness_assumed::*;
use vstd::prelude::*;

verus! {

/// **What the claim assumes of the run `w` that the trace `t` can be**: the ten assumptions, also
/// in the claim's own words; what they ask first, so that each says what it says; and that the
/// host's work named its sources honestly.
pub open spec fn assumed(t: SessionTrace, w: Served) -> bool {
    let (d, r, ran, sem) = (t.opened.d, w.r, t.world.ran, t.opened.sem);
    &&& run_of(t, w)
    &&& assumptions(sem, d, r, ran) && execution_assumptions(t, r) && kernel_assumption(t, r)
    &&& conditions(d, r, ran, t.opened.declared) && said_bare(sem, d, r, ran) && names_honest(ran)
        && sources_apart(ran)
}

/// **What was computed**: no value faulted or missed, so the claim speaks of the numbers; the bytes
/// that the GPU read of the picture and of the prompt are what the client sent; the rule, with its
/// kind "picture", fits the graph; and one record computes both places of the picture.
pub open spec fn computed_right(t: SessionTrace, w: Served) -> bool {
    let (d, r, sem) = (t.opened.d, w.r, t.opened.sem);
    &&& run_taint(sem, d, r) == ISet::<ValueId>::empty() && ingress_ok(sem.codecs, d, r)
        && graph_fits(d, t.opened.rules[0].links)
    &&& step_graph_wf(t.step_graph) && groups_in_one_invocation(optimized_graph(d), r)
}

/// **What the claim says of the request `q`, which has a picture**: it was computed after its whole
/// input, reads nothing of another's, and its client got its token; and that token was computed
/// from the picture, by a path of reads that goes through the picture's later place.
pub open spec fn request_served(t: SessionTrace, w: Served, q: ReqId) -> bool {
    let p = path_to_picture();
    &&& t.asked[q].inputs.len() == 2 && inputs_whole(t, w, 0) && reads_own(t, w, 0)
        && client_output_valid_in_trace(t, w, q) && table_asked(t, t.table)
    &&& read_path(optimized_graph(t.opened.d), t.step_graph, p) && p[0] == t.emitted[0].value
        && p.last() == (ValueId {
        step: picture_step(),
        node: t.opened.rules[0].links.aux_input_kinds[0].leaf,
    })
}

/// **All that the claim assumes holds of one run whose prompt has a picture, together with what the
/// claim says of the picture.**
pub proof fn lemma_picture_together()
    ensures
        assumed(session(), served()) && computed_right(session(), served()) && request_served(
            session(),
            served(),
            ReqId(0),
        ),
{
    lemma_assumed();
    lemma_computed_right();
    lemma_request_served();
}

/// The trace's deployment, run and meanings are this crate's.
proof fn lemma_session()
    ensures
        session().opened.d == deployment() && session().opened.sem == sem() && session().world.ran
            == host_ran() && served().r == run() && session().step_graph == step_graph()
            && session().table == table(),
        session().opened.rules[0] == rule() && session().asked[ReqId(0)] == request()
            && session().emitted[0] == emission(),
{
}

proof fn lemma_assumed()
    ensures
        assumed(session(), served()),
{
    lemma_session();
    lemma_run_of();
    lemma_declared();
    lemma_execution();
    lemma_kernels();
    lemma_device_duties();
    lemma_past();
    lemma_apart();
    lemma_ops();
    lemma_host_buffer();
    lemma_host_conditions();
    lemma_as_the_claim_says(session(), run());
    lemma_conditions_suffice(sem(), deployment(), run(), host_ran(), session().opened.declared);
}

proof fn lemma_computed_right()
    ensures
        computed_right(session(), served()),
{
    lemma_session();
    lemma_untainted();
    lemma_arrived();
    lemma_graph_fits();
    lemma_step_graph();
    lemma_groups();
}

proof fn lemma_request_served()
    ensures
        request_served(session(), served(), ReqId(0)),
{
    lemma_session();
    lemma_path_to_picture();
    lemma_claimed();
}

/// The part of it that speaks of the request.
proof fn lemma_claimed()
    ensures
        inputs_whole(session(), served(), 0) && reads_own(session(), served(), 0),
        client_output_valid_in_trace(session(), served(), ReqId(0)) && table_asked(
            session(),
            table(),
        ),
{
    let (t, w) = (session(), rule_run(session(), served(), 0));
    lemma_read();
    lemma_input_whole(w);
    lemma_reads_own(w);
    lemma_told(w);
    assert(inputs_whole(t, served(), 0)) by {
        reveal(inputs_whole);
    }
    lemma_fits();
    reveal(table_asked);
    reveal(entry_asked);
}

// ---------------------------------------------------------------- What is refused
/// The same steps, but the picture's two places in two records: the first beside the picture's own
/// step.
pub open spec fn cut_run() -> Run {
    Run {
        invocations: seq![
            invocation_at(0),
            PlanInvocation { steps: seq![StepId(1), StepId(2)], ..invocation_at(1) },
            PlanInvocation { steps: seq![StepId(3), StepId(4)], ..invocation_at(2) },
        ],
        ..run()
    }
}

/// **A picture that is cut over two records is refused**: the record of its first place does not
/// compute its second.
pub proof fn control_cut_picture()
    ensures
        !groups_in_one_invocation(optimized_graph(deployment()), cut_run()),
{
    let r = cut_run();
    let l = r.invocations[1].steps;
    assert(l[1] == StepId(2));
    assert(in_invocation(r, 1, StepId(2)));
    assert(r.step_graph.steps[2] == step_at(2));
    reveal(groups_in_one_invocation);
    reveal(runs_last_of_group);
}

} // verus!
