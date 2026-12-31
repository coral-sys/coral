//! **The run as the library's own stores are shown it** ([`shown_run`]). Under a rule that goes on
//! from rounds a store is told of a request by its rounds (`clauses::telling`). There the record
//! goes out under names of its own, where key `(-3, t)` is the round before, and the request's
//! positions are those of its pages. The store is shown the record under the names that its own
//! batch makes. The two agree at each key below 0 ([`lemma_run_renamed`]), and nothing is said of
//! the others. The source of a state's value is asked at those keys alone, so it carries over
//! (`names_carry::lemma_state_sourced_renamed`).
//!
//! Under any other rule the run is shown as it is.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    edges::session_edges,
    previous_steps::carries_chain,
    step_across::{across_names, backs_named, batch_over, lemma_back_key, Across},
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::{
        batch_steps, frame_names, lemma_batch_steps, kept_names, lemma_kept_names,
        lemma_value_names,
        told::{
            grows, lemma_laid_over_agree, lemma_told, lemma_told_batch, lemma_told_batch_stays,
            lemma_told_frame, lemma_untold, told_batch, Telling,
        },
        value_names, BatchedRequest,
    },
    names_carry::{agree_below_zero, renamed},
    store_driver::all_keep,
    store_served::batch_ran,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{input_edge, is_chain_to, Lineage, StepSchema};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    memory::{ItemKey, Names},
    plan_verifier::PlanInvocation,
    run::Run,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, StepGraph, StepId};
use vstd::prelude::*;

verus! {

/// How the stores are told of the steps of the graph `d`, under the step schema `g`.
pub(crate) open spec fn telling_of(d: StepGraph, g: StepSchema) -> Telling {
    Telling {
        graph: d,
        across: if carries_chain(g) {
            None
        } else {
            Some(session_edges(g).back)
        },
    }
}

/// **How the library's own stores are told of a request's steps**: by its pages' chain, or, where a
/// step goes on from the one before it on an edge of its own, by the steps along that edge, as the
/// step graph has them.
pub(crate) open spec fn telling(d: Lineage) -> Telling {
    telling_of(d.step_graph(), d.schema())
}

/// Each step that the batch runs is linked. Where the stores are told of another edge than that of
/// the pages, each batched request runs one step at most, and the plan, whose stores have `keeps`,
/// keeps one state a request.
#[verifier::opaque]
pub(crate) open spec fn told_right(
    t: Telling,
    b: Seq<BatchedRequest>,
    keeps: Seq<Option<u32>>,
) -> bool {
    t.across is Some ==> all_keep(keeps, 1) && forall|i: int|
        0 <= i < b.len() ==> (#[trigger] b[i]).count <= 1 && (b[i].count == 1
            ==> b[i].chain.last().0 < t.graph.steps.len())
}

/// The edge along which the stores are told of a request.
pub(crate) open spec fn told_edge(g: StepSchema) -> EdgeId {
    if carries_chain(g) {
        input_edge(g)->Some_0
    } else {
        session_edges(g).back
    }
}

/// Record `j` is one of which the stores were told by its rounds.
pub(crate) open spec fn told_by_rounds<A>(
    g: StepSchema,
    kinds: Seq<SubmittedAs>,
    acts: Seq<Option<A>>,
    j: int,
) -> bool {
    !carries_chain(g) && 0 <= j < kinds.len() && kinds[j] is Tokens && j < acts.len()
        && acts[j] is Some
}

/// The names that the batch of a record makes, as the stores are told of it. `prev`: the kept
/// outputs that the record may read.
pub(crate) open spec fn told_names(t: Telling, b: Batch, prev: Seq<StepId>) -> Names {
    value_names(kept_names(frame_names(told_batch(t, b.den()), StepId(0)), prev), b.held@)
}

/// **The run `r` as the stores are shown it**, for its records up to `k`. `kept`: the kept outputs
/// that each record may read.
pub(crate) open spec fn shown_run<A>(
    r: Run,
    g: StepSchema,
    kinds: Seq<SubmittedAs>,
    acts: Seq<Option<A>>,
    kept: spec_fn(int) -> Seq<StepId>,
    k: nat,
) -> Run {
    Run {
        invocations: Seq::new(
            r.invocations.len(),
            |j: int|
                if j <= k && told_by_rounds(g, kinds, acts, j) {
                    PlanInvocation {
                        names: told_names(telling_of(r.step_graph, g), kinds[j]->Tokens_0, kept(j)),
                        ..r.invocations[j]
                    }
                } else {
                    r.invocations[j]
                },
        ),
        ..r
    }
}

/// **Where a request's chain is on the edge between records, it is the run itself.**
pub(super) proof fn lemma_shown_as_is<A>(
    r: Run,
    g: StepSchema,
    kinds: Seq<SubmittedAs>,
    acts: Seq<Option<A>>,
    kept: spec_fn(int) -> Seq<StepId>,
    k: nat,
)
    requires
        carries_chain(g),
    ensures
        shown_run(r, g, kinds, acts, kept, k) == r,
{
    assert(shown_run(r, g, kinds, acts, kept, k).invocations =~= r.invocations);
}

/// **The names of a record of rounds agree with those of its told batch at each key below 0.**
pub(super) proof fn lemma_names_told(
    names: Names,
    bt: Batch,
    prev: Seq<StepId>,
    d: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
)
    requires
        !carries_chain(g) && bt.wf(),
        forall|i: int| 0 <= i < bt.den().len() ==> (#[trigger] bt.den()[i]).count <= 1,
        steps == batch_steps(bt.den(), bt.den().len() as int),
        batch_over(names, bt, frame_names(bt.den(), StepId(0)), prev),
        backs_named(names, d, session_edges(g).back, steps),
    ensures
        agree_below_zero(names, told_names(telling_of(d, g), bt, prev)),
{
    let (b, e, t) = (bt.den(), session_edges(g).back, telling_of(d, g));
    let (n, y) = (frame_names(b, StepId(0)), frame_names(told_batch(t, b), StepId(0)));
    bt.lemma_batch();
    reveal(batch_over);
    let a = choose|a: Across|
        names == #[trigger] value_names(kept_names(across_names(n, a), prev), bt.held@);
    let m = across_names(n, a);
    lemma_kept_names(m, prev);
    lemma_value_names(kept_names(m, prev), bt.held@);
    assert(agree_below_zero(m, y)) by {
        reveal(agree_below_zero);
        assert forall|k: ItemKey|
            #![trigger m.contains_key(k)]
            #![trigger y.contains_key(k)]
            k.group < 0 implies m.contains_key(k) == y.contains_key(k) && (m.contains_key(k)
            ==> m[k] == y[k]) by {
            lemma_told_frame(d, e, b, StepId(0), k);
            if k.group == -3 {
                lemma_back_key(names, d, e, steps, k);
                assert(kept_names(m, prev).contains_key(k) <==> m.contains_key(k));
            }
        }
    }
    lemma_laid_over_agree(m, y, prev, bt.held@);
}

/// **The told batch is the shown record's**: each of its chains is one of the graph, whole, along
/// the edge on which the rounds follow one another.
pub(super) proof fn lemma_told_ran(
    st: PlanInvocation,
    bt: Batch,
    prev: Seq<StepId>,
    d: StepGraph,
    g: StepSchema,
)
    requires
        !carries_chain(g) && bt.wf(),
        forall|i: int| 0 <= i < bt.den().len() ==> (#[trigger] bt.den()[i]).count <= 1,
        st.names == told_names(telling_of(d, g), bt, prev),
    ensures
        batch_ran(d, st, told_edge(g), StepId(0), told_batch(telling_of(d, g), bt.den())),
{
    let (b, e, t) = (bt.den(), session_edges(g).back, telling_of(d, g));
    bt.lemma_batch();
    lemma_told_batch(t, b);
    reveal(batch_ran);
    assert forall|i: int| 0 <= i < b.len() implies (#[trigger] told_batch(t, b)[i]).wf() && (
    told_batch(t, b)[i].chain.len() > 0 ==> is_chain_to(
        d,
        told_batch(t, b)[i].chain.last(),
        e,
        told_batch(t, b)[i].chain,
    )) by {
        assert(b[i].wf());
        if b[i].count == 1 {
            lemma_told(d, e, b[i]);
        } else {
            lemma_untold(d, e, b[i]);
        }
    }
}

/// What the stores were told of a record is said by the run's own graph too, which has its steps.
pub(super) proof fn lemma_told_in_run(
    r: StepGraph,
    d: StepGraph,
    g: StepSchema,
    b: Seq<BatchedRequest>,
    steps: Seq<StepId>,
)
    requires
        grows(r, d),
        forall|i: int| 0 <= i < b.len() ==> (#[trigger] b[i]).wf(),
        steps == batch_steps(b, b.len() as int),
        forall|t: int| 0 <= t < steps.len() ==> (#[trigger] steps[t]).0 < r.steps.len(),
    ensures
        told_batch(telling_of(d, g), b) == told_batch(telling_of(r, g), b),
{
    let (t, u) = (telling_of(r, g), telling_of(d, g));
    lemma_told_batch(t, b);
    lemma_told_batch(u, b);
    if !carries_chain(g) {
        assert forall|i: int|
            0 <= i < b.len() && (#[trigger] b[i]).count == 1 implies b[i].chain.last().0
            < r.steps.len() by {
            assert(b[i].wf());
            reveal(BatchedRequest::wf);
            assert(b[i].chain[b[i].chain.len() - b[i].count + 0] == StepId(b[i].first));
            lemma_batch_steps(b, b.len() as int, i, 0);
        }
        lemma_told_batch_stays(t, u, b);
    }
}

/// **The run and the one that is shown differ in names alone, and agree at each key below 0**,
/// if the names of each record do of which the stores were told by its rounds.
pub(super) proof fn lemma_run_renamed<A>(
    r: Run,
    g: StepSchema,
    kinds: Seq<SubmittedAs>,
    acts: Seq<Option<A>>,
    kept: spec_fn(int) -> Seq<StepId>,
    k: nat,
)
    requires
        forall|j: int|
            0 <= j <= k && j < r.invocations.len() && #[trigger] told_by_rounds(g, kinds, acts, j)
                ==> agree_below_zero(
                r.invocations[j].names,
                told_names(telling_of(r.step_graph, g), kinds[j]->Tokens_0, kept(j)),
            ),
    ensures
        renamed(r, shown_run(r, g, kinds, acts, kept, k)),
{
    let s = shown_run(r, g, kinds, acts, kept, k);
    reveal(renamed);
    assert forall|j: int| 0 <= j < r.invocations.len() implies {
        let (a, b) = (#[trigger] r.invocations[j], s.invocations[j]);
        &&& b == PlanInvocation { names: b.names, ..a }
        &&& agree_below_zero(a.names, b.names)
    } by {
        if !(j <= k && told_by_rounds(g, kinds, acts, j)) {
            reveal(agree_below_zero);
        }
    }
}

} // verus!
