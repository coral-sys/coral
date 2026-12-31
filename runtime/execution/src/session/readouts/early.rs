//! **A record may be sent before the outputs that it is fed are delivered**, if they were read back
//! (`feeds_ready`). An output that waits for its delivery never enters the engine's `Outputs`,
//! since an entry there says that it was delivered and that the request continues. So linking
//! receives it separately from the engine.
#[cfg(verus_keep_ghost)]
use crate::session::control::deliver::Readout;
#[cfg(verus_keep_ghost)]
use crate::session::control::{
    fed_last, fed_rows, fed_up, EngineHandle, FedToken, StepsToLink, LinkInputs,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// **Link `l` feeds the output `x`, which was read back and is not delivered yet**; it may only if
/// all of the following hold.
///
/// `x` is of the same request, at the step that the link's chain parent names. (The caller has to
/// know that `x` waits for its delivery.)
///
/// The rule adds one step a record.
///
/// The request's chain, counted in the steps linked so far, does not pass the rule's `max_steps`.
/// Otherwise a delivery would have ended the request.
///
/// The row has the output's token, by the rule's own check.
///
/// The other values that the step takes in depend only on the request and the place. This needs no
/// condition, since the types of the rule's `place_leaf` and `request_leaf` ensure it.
#[verifier::opaque]
pub open spec fn feeds_ready<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    x: Readout,
) -> bool {
    let g = h.steps().schema();
    &&& l.take matches LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(bytes) }
        && tokens == 1 && bytes@.len() == g.input_form.width
    &&& h.rule().width() == 1
    &&& g.chain < l.parents@.len()
    &&& h.steps().fact(l.parent(g.chain as int)) matches Some(f) && {
        &&& h.outputs().client(f.req) == x.note.req && f.step == Some(StepId(x.note.step as nat))
        &&& h.steps().requests().reqs.contains_key(f.req) && f.chain.len() + 1
            <= h.rule().max_steps(h.steps().requests().reqs[f.req].input)
    }
    &&& h.rule().feed_ok(fed_last(x.out@, 1), fed_up(1), fed_rows(g.input_form, l.take))
}

/// What linking requires of a fed token: an output that was delivered at the chain parent, one that
/// waits in `ready`, or one that only the GPU has (`gpu_feed_ok`).
#[verifier::opaque]
pub open spec fn feed_checked<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    ready: Seq<Readout>,
) -> bool {
    l.take is Fed ==> h.feed_ok(l) || h.gpu_feed_ok(l) || exists|i: int|
        0 <= i < ready.len() && feeds_ready(h, l, #[trigger] ready[i])
}

/// Control: an output of another request is refused, though it waits.
proof fn lemma_other_request_refused<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    x: Readout,
)
    requires
        h.steps().fact(l.parent(h.steps().schema().chain as int)) matches Some(f)
            && h.outputs().client(f.req) != x.note.req,
    ensures
        !feeds_ready(h, l, x),
{
    reveal(feeds_ready);
}

/// Control: an output of the same request is refused if it is of another step than the chain
/// parent.
proof fn lemma_other_step_refused<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    x: Readout,
)
    requires
        h.steps().fact(l.parent(h.steps().schema().chain as int)) matches Some(f) && f.step != Some(
            StepId(x.note.step as nat),
        ),
    ensures
        !feeds_ready(h, l, x),
{
    reveal(feeds_ready);
}

/// Control: a step past the request's limit is refused, even if the steps before it were not
/// delivered yet.
proof fn lemma_past_limit_refused<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    x: Readout,
)
    requires
        h.steps().fact(l.parent(h.steps().schema().chain as int)) matches Some(f) && f.chain.len()
            >= h.rule().max_steps(h.steps().requests().reqs[f.req].input),
    ensures
        !feeds_ready(h, l, x),
{
    reveal(feeds_ready);
}

/// Control: a token that only the GPU has is refused, since nothing compared it with this output.
proof fn lemma_unread_token_refused<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    x: Readout,
    step: usize,
)
    requires
        l.take matches LinkInputs::Fed { token_id, .. } && token_id == FedToken::FromStep(step),
    ensures
        !feeds_ready(h, l, x),
{
    reveal(feeds_ready);
}

/// Control: a token that the rule does not take after this output is refused.
proof fn lemma_other_token_refused<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    x: Readout,
)
    requires
        !h.rule().feed_ok(
            fed_last(x.out@, 1),
            fed_up(1),
            fed_rows(h.steps().schema().input_form, l.take),
        ),
    ensures
        !feeds_ready(h, l, x),
{
    reveal(feeds_ready);
}

} // verus!
