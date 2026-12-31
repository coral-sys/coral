//! **What the statements about groups refuse**: each case is one that a clause was written for, and
//! without that clause it passes.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::requests::values::*;

verus! {

/// Kind 0: a value of 4 input tokens, with the tokens 10 to 13, computed together.
spec fn one_kind() -> Seq<ValueLink> {
    seq![ValueLink { edge: EdgeId(5), stage: StageId(5), first: 10, tokens: 4, together: true }]
}

/// A step graph that ends inside a group is not well formed. A link that takes in the first input
/// token of a value and no more would leave one.
proof fn control_cut_group(d: StepGraph, s: StepId)
    requires
        s.0 < d.steps.len(),
        d.steps[s.0 as int].last.0 >= d.steps.len(),
    ensures
        !step_graph_wf(d),
{
    if step_graph_wf(d) {
        lemma_last_in(d, s);
    }
}

/// A step that follows another step of its group over a second edge does not leave the group whole.
/// An edge beside the input edge that chains inside a link would do that.
proof fn control_second_chain(d: StepGraph, s: StepId, e: EdgeId)
    requires
        s.0 + 1 < d.steps.len() && e != d.group,
        d.steps[s.0 as int].last == StepId(s.0 + 1) && d.steps[s.0 as int + 1].last == StepId(
            s.0 + 1,
        ),
        parent(d, StepId(s.0 + 1), e) == Some(s),
    ensures
        !step_graph_wf(d),
{
    if step_graph_wf(d) {
        assert(group_whole(d, s));
        reveal(group_whole);
        assert(parent(d, StepId(s.0 + 1), e) is Some);
    }
}

/// The keys 10 to 13 of number 0 are the four places of the value, and only 10 begins it.
proof fn lemma_one_kind(x: nat)
    requires
        10 <= x < 14,
    ensures
        valued(one_kind(), x) && starts_whole(one_kind(), x) == (x == 10),
{
    let vs = one_kind();
    assert(vs.len() == 1 && vs[0].first == 10 && vs[0].tokens == 4);
    assert(may_stand(vs, x)) by {
        assert(places(vs[0], x));
    }
    lemma_place_low(vs, x, 0);
    lemma_key_says(vs, x, 0);
    assert(key_of(vs, x, 0) == x) by {
        vstd::arithmetic::mul::lemma_mul_basics(span(vs) as int);
    }
    assert(number_of(vs, x, 0) is Some && token_id_of(vs, x) == x);
    lemma_read_valued(vs, x, 0);
    lemma_starts(vs, x, 0);
}

/// A second branch out of the middle of a value: the step at the value's second place follows a
/// step that is not the one straight before it. The group of the first place ends on a step that
/// the branch does not have.
proof fn control_branch_in_value(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId)
    requires
        l.values == one_kind() && s.0 < d.steps.len(),
        line(t.steps, s).token matches Some(x) && token_id_in(x) == 11 && !line(t.steps, s).fed,
        parent(d, s, l.input_edge) matches Some(p) && p.0 + 1 < s.0,
    ensures
        !groups_right(d, l, t),
{
    reveal(groups_right);
    lemma_one_kind(11);
    assert(continues_input_value(l.values, line(t.steps, s)));
}

/// A prompt that ends in a value: its last step would give an output and be of another stage than
/// the rest of its group.
proof fn control_ends_in_value(tokens: Seq<TensorDataV>)
    requires
        tokens.len() > 0 && token_id_in(tokens.last()) == 13,
    ensures
        !input_tokens_whole(one_kind(), tokens),
{
    reveal(input_tokens_whole);
    lemma_one_kind(13);
}

} // verus!
