//! The steps and edges block refinement runs on, whatever the model.
//!
//! A step of the step graph is one prompt token (it holds the token and nothing else) or one round
//! over the whole prompt and the whole block. Every round reads its request's prompt tokens along
//! the prompt edge, and along the round edge the block the round before it left. A first round has
//! no round before it: that window holds no step, and the round starts from a block of masks.
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// A node of the model graph.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn node(i: nat) -> GraphNodeId {
    GraphNodeId { base: i, sub: 0 }
}

/// The edge from a round to the round before it; a first round has no parent on it.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn round_edge() -> EdgeId {
    EdgeId(0)
}

/// The edge from every step to the step that holds the weights.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn load_edge() -> EdgeId {
    EdgeId(1)
}

/// The edge from a prompt token to the token before it, and from every round to the last prompt
/// token.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn prompt_edge() -> EdgeId {
    EdgeId(2)
}

/// Every prompt token, first token first, from a round.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn whole_prompt() -> DepWindow {
    DepWindow { edge: prompt_edge(), lo: 1, hi: None, pick: Pick::Each }
}

/// The round before a round; no step at a first round.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn round_before() -> DepWindow {
    DepWindow { edge: round_edge(), lo: 1, hi: Some(2), pick: Pick::Each }
}

/// The step that holds the weights.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn load_step() -> DepWindow {
    DepWindow { edge: load_edge(), lo: 1, hi: Some(2), pick: Pick::Each }
}

/// The stage of a prompt token.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn prompt_stage() -> StageId {
    StageId(0)
}

/// The stage of a denoising round.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn round_stage() -> StageId {
    StageId(1)
}

/// The stage of the step that holds the weights.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn load_stage() -> StageId {
    StageId(2)
}

/// Where rounds stand in the graph: they follow one another on the round edge, with the prompt's
/// parent kept; prompt tokens follow one another on the prompt edge, and a first round follows the
/// last of them and no round. A later round reads the block before it through a window. No leaf but
/// the prompt token comes from outside.
#[verifier::opaque]
pub open spec fn round_links(prompt_node: GraphNodeId, emit: GraphNodeId) -> LinksV {
    LinksV {
        across: round_edge(),
        within: round_edge(),
        kept: seq![prompt_edge()],
        input_edge: prompt_edge(),
        input_node: prompt_node,
        input_first: false,
        input_stage: prompt_stage(),
        first_stage: round_stage(),
        stage: round_stage(),
        fed: false,
        feed: None,
        output: emit,
        leaves: Seq::empty(),
        load_edge: load_edge(),
        load_stage: load_stage(),
        aux_input_kinds: Seq::empty(),
    }
}

// ---------------------------------------------------------------- The step graph
/// The current-step window is the step itself.
pub proof fn lemma_window_now(d: StepGraph, s: StepId)
    ensures
        window_steps(d, s, now()) =~= seq![s],
{
    reveal_with_fuel(ancestor, 1);
}

/// The steps a one-step window on edge `e` holds: the parent there, if there is one.
// verus-lint: allow(no-new-open-spec): a named edge, window or stage, read as stated by every lemma about rounds
pub open spec fn one_before(d: StepGraph, s: StepId, e: EdgeId) -> Seq<StepId> {
    match parent(d, s, e) {
        Some(p) => seq![p],
        None => Seq::empty(),
    }
}

/// The window onto the step before on edge `e` holds that step, or none.
pub proof fn lemma_window_before(d: StepGraph, s: StepId, e: EdgeId)
    ensures
        window_steps(d, s, DepWindow { edge: e, lo: 1, hi: Some(2), pick: Pick::Each })
            =~= one_before(d, s, e),
{
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 1);
}

/// Two steps with one parent on the prompt edge read the same prompt.
pub proof fn lemma_same_prompt(d: StepGraph, s: StepId, p: StepId)
    requires
        parent(d, s, prompt_edge()) == parent(d, p, prompt_edge()),
    ensures
        window_steps(d, s, whole_prompt()) =~= window_steps(d, p, whole_prompt()),
{
    assert(depth(d, s, prompt_edge()) == depth(d, p, prompt_edge()));
    assert forall|k: nat| k >= 1 implies #[trigger] ancestor(d, s, prompt_edge(), k) == ancestor(
        d,
        p,
        prompt_edge(),
        k,
    ) by {
        lemma_same_ancestor(d, s, p, k);
    }
}

proof fn lemma_same_ancestor(d: StepGraph, s: StepId, p: StepId, k: nat)
    requires
        parent(d, s, prompt_edge()) == parent(d, p, prompt_edge()),
        k >= 1,
    ensures
        ancestor(d, s, prompt_edge(), k) == ancestor(d, p, prompt_edge(), k),
    decreases k,
{
    if k == 1 {
        reveal_with_fuel(ancestor, 2);
    } else {
        lemma_same_ancestor(d, s, p, (k - 1) as nat);
    }
}

} // verus!
