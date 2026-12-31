//! **A step that holds a value, in the record**: one more line, of no request, which took in no
//! input token. It changes no request, and every other line stays.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// What linking knows of a step that holds the value `v`.
// verus-lint: allow(no-new-open-spec): one record with its five fields written out
pub open spec fn value_news(v: HeldValue) -> PushedStep {
    PushedStep { req: None, token: None, fed: false, took: None, value: Some(v) }
}

/// The record `t` with one more step, which holds the value `v`.
// verus-lint: allow(no-new-open-spec): one line more on a list
pub open spec fn value_pushed(t: LineageLog, v: HeldValue) -> LineageLog {
    LineageLog {
        steps: t.steps.push(
            StepLine {
                req: None,
                token: None,
                fed: false,
                took: None,
                base: StepId(t.steps.len()),
                value: Some(v),
            },
        ),
        ..t
    }
}

/// The record with a value's step is the record with that step pushed, whatever the step graph says
/// of the step's parent.
pub proof fn lemma_value_pushed(t: LineageLog, d2: StepGraph, e: EdgeId, v: HeldValue)
    ensures
        push_step(t, parent(d2, StepId(t.steps.len()), e), value_news(v)) == value_pushed(t, v),
        push_all(t, d2, e, seq![value_news(v)]) == value_pushed(t, v),
{
    let news = seq![value_news(v)];
    assert(news.drop_last() =~= Seq::<PushedStep>::empty());
    reveal_with_fuel(push_all, 2);
    assert(push_all(t, d2, e, news.drop_last()) == t);
    assert(news.last() == value_news(v));
}

/// **The record stays right**: the new line says nothing that has to be shown.
pub proof fn lemma_value_requests(t: LineageLog, d: StepGraph, e: EdgeId, st: Step, v: HeldValue)
    requires
        requests_ok(t, d, e),
    ensures
        requests_ok(value_pushed(t, v), step_graph_push(d, st), e),
{
    lemma_ok_len(t, d, e);
    lemma_push(t, d, e, st, value_news(v));
    lemma_value_pushed(t, step_graph_push(d, st), e, v);
}

} // verus!
