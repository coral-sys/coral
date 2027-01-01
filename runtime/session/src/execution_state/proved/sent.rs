//! **The engine's and the path's part of a submission**: the numbers of the records, the engine
//! with its slices, what was delivered last, what only grows, and the run that goes on. The
//! statements are in `steps::submit`.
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
use coral_runtime_execution::session::control::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_later_parts, lemma_runs_later, lemma_submit_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{
    first_lines, lemma_table_next, lemma_table_stays, says_same, table_next, table_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{
    inputs_below, lemma_clauses, lemma_ran, lemma_took, settled,
};
use coral_runtime_session_tables::ids::StoreShape;
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, lemma_step_graph_links, lemma_linked_in_turn, record_below,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{run_extends, same_inputs};
use vstd::prelude::*;

verus! {

/// **The path before and after**, and the engine's steps: what the calls' contracts say of both. A
/// session that submits had not stopped, so every linked step had run. After the call as many have
/// run as before, or every step that is then linked.
proof fn lemma_sent<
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
            let (p0, p1, a, b) = (
                t.old.path.view(),
                t.new.path.view(),
                t.old.handle.steps(),
                t.new.handle.steps(),
            );
            &&& t.new.path.startup() == t.old.path.startup() && t.new.links() == t.old.links()
            &&& path_later(p0, p1) && p1.opened == p0.opened && p1.stores == p0.stores
            &&& p1.landed == p0.landed && p1.finished_records == p0.finished_records && p0.next
                <= p1.next
            &&& p0.finished_records <= p0.next <= p0.lists.2.len() && p0.lists.2.is_prefix_of(
                p1.lists.2,
            )
            &&& p1.sides.live() == (s.r is Ok)
            &&& p1.lists.2.len() <= p0.lists.2.len() + s.updates() + 1
            &&& s.r is Ok ==> p0.next == p0.lists.2.len() && p1.next == p0.next + s.updates() + 1
                && p1.lists.2.len() == p1.next && p1.in_flight.len() > 0
            &&& b == s.linked.steps() && a.inv() && b.inv() && t.new.handle.name()
                == t.old.handle.name() && b.schema() == a.schema()
            &&& a.step_graph().steps.is_prefix_of(b.step_graph().steps)
                && a.requests().steps.is_prefix_of(b.requests().steps)
            &&& reqs_later(a.requests(), b.requests())
            &&& t.old.ran() == a.step_graph().steps.len() && a.step_graph().steps.len()
                <= b.step_graph().steps.len()
            &&& t.new.ran() == if p1.lists.2.len() == p0.lists.2.len() + s.updates() + 1 {
                b.step_graph().steps.len()
            } else {
                a.step_graph().steps.len()
            }
        }),
{
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    let d = t.old.path.startup().served().d();
    let (a, b) = (t.old.handle.steps(), s.linked.steps());
    reveal(sent_path);
    reveal(sent_links);
    assert(path_state(p0, d) && t.old.handle.inv() && t.old.ran() == a.step_graph().steps.len())
        by {
        t.old.lemma_path_state();
        t.old.lemma_engine_right();
        t.old.lemma_caught_up();
        reveal(engine_right);
        reveal(caught_up);
    }
    lemma_state(p0, d);
    assert(p0.lists.0.len() == p0.lists.2.len()) by {
        t.old.lemma_written_right();
        reveal(written_right);
    }
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_later_parts(p0, p1);
    t.old.handle.lemma_steps();
    t.new.handle.lemma_steps();
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    assert(a.step_graph().steps.len() <= b.step_graph().steps.len());
    assert(s.at.steps@.steps.len() == b.step_graph().steps.len() - a.step_graph().steps.len()) by {
        reveal(sent_record);
    }
    lemma_ran(p0.lists.2, p1.lists.2, s.updates(), s.at.steps@.steps);
}

/// The readouts and the path count the same records. After a failure more records may be on the
/// list than were noted.
pub(in crate::execution_state) proof fn lemma_submit_numbers<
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
        numbers_right(t.new.reads, t.new.path.view(), t.new.fault is Some),
{
    lemma_sent(t, s);
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    assert(numbers_right(t.old.reads, t.old.path.view(), false)) by {
        t.old.lemma_numbers_right();
    }
    assert(t.new.fault is Some == (s.r is Err)) by {
        reveal(sent_ghosts);
    }
    reveal(sent_notes);
    reveal(numbers_right);
}

/// **The engine's stores still match the path's** if the engine has the same chain stores.
proof fn lemma_stores_kept<O: OpList, R: StepRule<O>, U>(
    h0: EngineHandle<O, R>,
    h1: EngineHandle<O, R>,
    stores: (Seq<StoreShape>, Seq<int>),
    opened: Seq<PlanOpened<U>>,
)
    requires
        stores_right(h0, stores, opened),
        h1.chain_stores() == h0.chain_stores(),
    ensures
        stores_right(h1, stores, opened),
{
    reveal(stores_right);
}

/// The engine is verified startup's, and no fewer steps are linked than ran
/// (`steps_took::lemma_ran`).
pub(in crate::execution_state) proof fn lemma_submit_engine<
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
        engine_right(
            t.new.handle,
            t.new.policy,
            t.new.path.startup().step_rule(),
            t.new.path.startup().opened_from().row_shape,
            t.new.ran(),
        ),
        stores_right(
            t.new.handle,
            t.new.path.view().stores,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    lemma_sent(t, s);
    let (o, h0, h1) = (t.old.path.startup(), t.old.handle, t.new.handle);
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    assert(engine_right(h0, t.old.policy, o.step_rule(), o.opened_from().row_shape, t.old.ran())
        && stores_right(h0, p0.stores, p0.opened.0.spec_plans())) by {
        t.old.lemma_engine_right();
        t.old.lemma_stores_right();
    }
    reveal(sent_links);
    assert(h1.chain_stores() == h0.chain_stores());
    lemma_stores_kept(h0, h1, p0.stores, p0.opened.0.spec_plans());
    // As many ran as before, or all that are linked after the call.
    super::whole_groups::lemma_whole_now(h0.steps());
    super::whole_groups::lemma_whole_now(h1.steps());
    super::whole_groups::lemma_whole_stays(
        h0.steps(),
        h1.steps(),
        h0.steps().step_graph().steps.len(),
    );
    reveal(engine_right);
}

/// No record was collected, so the pages count no further record as over. And the engine knows
/// whether the session stopped.
pub(in crate::execution_state) proof fn lemma_submit_watermark<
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
        watermark_right(t.new.handle, t.new.reads.collected(), t.new.fault is Some),
{
    lemma_sent(t, s);
    let c = t.old.reads.collected();
    assert(watermark_right(t.old.handle, c, t.old.fault is Some)) by {
        t.old.lemma_watermark_right();
    }
    assert(t.new.reads.collected() == c) by {
        reveal(sent_notes);
    }
    assert(t.new.fault is Some == (s.r is Err)) by {
        reveal(sent_ghosts);
    }
    reveal(sent_links);
    reveal(watermark_right);
}

/// After an Ok every linked step is in a record.
pub(in crate::execution_state) proof fn lemma_submit_caught_up<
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
        s.r is Ok,
    ensures
        caught_up(t.new.handle, t.new.ran(), t.new.path.view().next),
{
    lemma_sent(t, s);
    reveal(sent_links);
    reveal(caught_up);
    assert(t.old.handle.taken().len() <= t.old.path.view().next) by {
        t.old.lemma_caught_up();
    }
}

/// The outputs that were delivered last are the same ones.
pub(in crate::execution_state) proof fn lemma_submit_gave<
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
        gave_right(t.new.gave@, t.new.reads, t.new.handle),
{
    assert(gave_right(t.old.gave@, t.old.reads, t.old.handle)) by {
        t.old.lemma_gave_right();
    }
    assert(t.new.handle.outputs() == t.old.handle.outputs()) by {
        reveal(sent_links);
    }
    assert(t.new.gave == t.old.gave) by {
        reveal(sent_ghosts);
    }
    reveal(sent_notes);
    reveal(gave_right);
}

/// **The request table only grows** when steps are linked and the run has more of them. It is right
/// for the old lines, so also for the longer ones, and then it takes in the new requests
/// (`lemma_table_next`). `w2`: the run with the first `n` steps.
pub(in crate::execution_state) proof fn lemma_table_grew(
    a: Lineage,
    b: Lineage,
    w: Served,
    w2: Served,
    l: LinksV,
    n: nat,
)
    requires
        a.inv() && b.inv(),
        schema_links(b.schema()) == step_graph_links(l),
        a.step_graph().steps.is_prefix_of(b.step_graph().steps) && a.requests().steps.is_prefix_of(
            b.requests().steps,
        ),
        reqs_later(a.requests(), b.requests()),
        w.r.step_graph.steps == a.step_graph().steps && table_right(w, l, a.requests()),
        a.step_graph().steps.len() <= n <= b.step_graph().steps.len(),
        w2.r.step_graph == (StepGraph {
            steps: b.step_graph().steps.take(n as int),
            ..b.step_graph()
        }),
        w2.m == table_next(w.m, record_below(b.requests(), n), w2.r.step_graph, l),
    ensures
        requests_kept(w.m, w2.m),
{
    let n0 = a.step_graph().steps.len();
    a.lemma_lines();
    b.lemma_lines();
    assert(says_same(a.requests(), b.requests(), n0)) by {
        reveal(says_same);
        reveal(reqs_later);
        assert(first_lines(b.requests(), n0).steps =~= first_lines(a.requests(), n0).steps);
    }
    lemma_table_stays(w, w, l, a.requests(), b.requests());
    b.lemma_marked_below(n);
    lemma_step_graph_links(l);
    assert(w.r.step_graph.steps =~= w2.r.step_graph.steps.subrange(0, n0 as int));
    lemma_table_next(w, w2, l, b.requests());
}

/// **What the steps took in and the request table only grow**: both are set for the steps that the
/// list runs after the call (`lemma_took`, `lemma_table_grew`), from a run of the state before.
proof fn lemma_sent_took<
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
        requests_kept(t.old.table@, t.new.table@),
        took_later(t.old.took@, t.new.took@, t.old.ran()),
{
    lemma_sent(t, s);
    let (w, l, rule, n) = (t.w, t.links(), t.old.handle.rule(), t.new.ran());
    let (a, b, v) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        leaf_value_rules::<L::Ops, R>(rule),
    );
    let n0 = a.step_graph().steps.len();
    let step_graph = StepGraph { steps: b.step_graph().steps.take(n as int), ..b.step_graph() };
    let w2 = Served {
        r: Run { step_graph, ingress: t.new.took@.values, engine_fed: t.new.took@.fed, ..w.r },
        m: t.new.table@,
        ..w
    };
    assert(w.m == t.old.table@ && w.r.ingress == t.old.took@.values && w.r.engine_fed
        == t.old.took@.fed && w.r.step_graph.steps == a.step_graph().steps.take(n0 as int)) by {
        reveal(ExecutionState::is_run);
    }
    assert(a.step_graph().steps.take(n0 as int) =~= a.step_graph().steps);
    assert(rule == t.old.path.startup().step_rule() && schema_links(a.schema()) == step_graph_links(
        l,
    )) by {
        t.old.lemma_engine_right();
        reveal(engine_right);
    }
    assert(requests_right(a, w, rule)) by {
        assert(t.old.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    assert(inputs_below(w.r) && table_right(w, l, a.requests())) by {
        reveal(requests_right);
        lemma_clauses::<L::Ops, R>(a, w, rule);
    }
    // The values.
    assert(settled(b, w, w2, l, v, n)) by {
        reveal(sent_ghosts);
        reveal(settled);
    }
    // The graph of the lineage is still the rule's, and each step has its line.
    super::requests::lemma_ground_of(t.old, w);
    b.lemma_lines();
    lemma_took(b, w, w2, l, v, n);
    assert(took_later(t.old.took@, t.new.took@, t.old.ran())) by {
        reveal(same_inputs);
        reveal(took_later);
    }
    assert(w2.m == table_next(w.m, record_below(b.requests(), n), step_graph, l)) by {
        reveal(sent_ghosts);
    }
    lemma_table_grew(a, b, w, w2, l, n);
}

/// A submission takes nothing back.
pub(in crate::execution_state) proof fn lemma_submit_grew<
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
        t.new.grew(&t.old),
{
    lemma_sent(t, s);
    lemma_sent_took(t, s);
    let (old, new) = (t.old, t.new);
    assert(old.kinds@.is_prefix_of(new.kinds@)) by {
        assert(old.kinds@.len() == old.path.view().lists.2.len()) by {
            old.lemma_written_right();
            reveal(written_right);
        }
        reveal(sent_ghosts);
        assert(old.kinds@ =~= new.kinds@.subrange(0, old.kinds@.len() as int));
    }
    assert(new.session_num == old.session_num && new.intake == old.intake) by {
        reveal(sent_ghosts);
    }
    assert(old.fault is None && new.handle.rule() == old.handle.rule()) by {
        reveal(sent_links);
    }
    let (e, h) = (old.reads.emitted(), old.delivery.history());
    assert(e.is_prefix_of(e) && h.is_prefix_of(h));
    reveal(sent_notes);
}

/// **The run goes on**: the older records keep their steps, plans, arguments and names.
pub(in crate::execution_state) proof fn lemma_submit_run<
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
        same_inputs(t.w.r, t.w2.r) && requests_kept(t.w.m, t.w2.m),
    ensures
        run_later(t.w, t.w2),
{
    lemma_sent(t, s);
    let (a, b, w, w2) = (
        t.old.handle.steps().step_graph().steps,
        t.new.handle.steps().step_graph().steps,
        t.w,
        t.w2,
    );
    reveal(ExecutionState::is_run);
    lemma_runs_later(t.old.path.view(), t.new.path.view(), w.d, w.r, w2.r);
    assert(w2.r.emitted == w.r.emitted) by {
        reveal(sent_notes);
    }
    assert(run_extends(w.r, w2.r)) by {
        reveal(run_extends);
        assert(w.r.step_graph.steps =~= w2.r.step_graph.steps.subrange(
            0,
            w.r.step_graph.steps.len() as int,
        ));
        assert(w.r.emitted =~= w2.r.emitted.subrange(0, w.r.emitted.len() as int));
    }
    reveal(run_later);
}

} // verus!
