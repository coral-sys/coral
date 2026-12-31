//! **A step that holds a value keeps what lineage keeps of its steps** ([`steps_wf`]): it is of
//! no request and took in no input token, so nothing is asked of it, and no other step changes.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::super::requests::value_pushed::*;
use super::*;
use vstd::prelude::*;

verus! {

/// [`steps_wf`] stays true with one more step, which holds the value `v`.
pub(in crate::lineage) proof fn lemma_steps_value(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    next: u64,
    st: Step,
    v: HeldValue,
)
    requires
        steps_wf(d, g, t, next),
        t.steps.len() == d.steps.len(),
    ensures
        steps_wf(step_graph_push(d, st), g, value_pushed(t, v), next),
{
    let (l, d2, t2) = (schema_links(g), step_graph_push(d, st), value_pushed(t, v));
    reveal(steps_wf);
    lemma_value_pushed(t, d2, l.input_edge, v);
    lemma_push_all_steps(d, d2, l, t, d2, seq![value_news(v)]);
    assert(steps_ok(d2, l, t2)) by {
        reveal(steps_ok);
        assert forall|s: StepId| s.0 < d2.steps.len() implies #[trigger] step_ok(d2, l, t2, s) by {
            if s.0 == d.steps.len() {
                reveal(step_ok);
                reveal(known_input_tokens_ok);
            }
        }
    }
    assert(t2.steps[0] == t.steps[0]);
    assert forall|i: int| 1 <= i < t2.steps.len() implies (#[trigger] t2.steps[i]).req is Some
        || t2.steps[i].value is Some by {
        if i < t.steps.len() {
            assert(t2.steps[i] == t.steps[i]);
        }
    }
    assert(last_input_is_first_output(d2, g, t2)) by {
        assert forall|q: ReqId| #[trigger]
            t2.reqs.contains_key(q) && t2.reqs[q].last is Some
                && g.rule.input_first implies t2.reqs[q].last->Some_0.0 < d2.steps.len()
            && d2.steps[t2.reqs[q].last->Some_0.0 as int].stage == StageId(
            g.rule.first_stage as nat,
        ) by {
            assert(t.reqs.contains_key(q));
            assert(d2.steps[t.reqs[q].last->Some_0.0 as int]
                == d.steps[t.reqs[q].last->Some_0.0 as int]);
        }
    }
}

} // verus!
