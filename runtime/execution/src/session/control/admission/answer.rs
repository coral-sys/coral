//! What a session admits.
//!
//! A client's `submit` runs while another thread changes the session, so its postcondition may read
//! only what no thread changes: the step rule, the places and the form of an input row (`Terms`),
//! fixed when the session opens. `admits` is a fact of a request and these alone, and only a
//! request for which it holds gets a stream. The converse is not claimed: any request may be
//! answered `Busy` or `Faulted`, and a step rule may refuse one that its `admits_ok` allows.
#[cfg(verus_keep_ghost)]
use super::super::{EngineHandle, OpList, StepRule};
#[cfg(verus_keep_ghost)]
use super::words::holds_int;
#[cfg(verus_keep_ghost)]
use super::{one_word_input_tokens, rows_of_view};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_session_tables::lineage::StepInputForm;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqInput;
use vstd::prelude::*;

verus! {

/// What a session admits requests by, fixed when it opens.
pub ghost struct Terms<R> {
    /// The step rule.
    pub rule: R,
    /// The number of places that the deployment has for a request's steps.
    pub places: nat,
    /// The form of one row of the graph's input.
    pub form: StepInputForm,
}

/// The terms of a session whose emitter is `e` and whose engine is `h`.
// verus-lint: allow(no-new-open-spec): three fields, which admission and its callers read
pub open spec fn terms_of<O: OpList, R: StepRule<O>, W>(
    e: Emitter<R::ReqState, W>,
    h: EngineHandle<O, R>,
) -> Terms<R> {
    Terms { rule: h.rule(), places: e.limit() as nat, form: h.steps().schema().input_form }
}

/// Tensor `v` can be written as whole rows of form `f`: it is in the form already, or both have one
/// integer per row and the form's number format holds each of its integers.
// verus-lint: allow(no-new-open-spec): what admission takes in, which a caller of submit reads
#[verifier::opaque]
pub open spec fn row_fits(f: StepInputForm, v: TensorDataV) -> bool {
    rows_of_view(f, v) || one_word_input_tokens(f, v) && forall|j: int|
        0 <= j < v.count() ==> holds_int(f.codec->Int_0, #[trigger] v.words()[j])
}

/// The request's first input has at least one row and fits the graph's input. The auxiliary inputs
/// of the request are judged by the rule's links (`aux_inputs::lists_aux_inputs`).
// verus-lint: allow(no-new-open-spec): what admission takes in, which a caller of submit reads
pub open spec fn input_fits(f: StepInputForm, q: ReqInput) -> bool {
    q.inputs.len() > 0 && row_fits(f, q.inputs[0].data) && q.inputs[0].data.shape[0] > 0
}

/// **What a session with terms `t` admits**: a request that its step rule admits, whose input fits
/// the graph, and for which the deployment has room for all the steps it may take. These are the
/// rule's `max_steps` and the candidates that a record may run past them, one less than the rule's
/// width.
// verus-lint: allow(no-new-open-spec): what the engine admits, which a caller of submit reads
pub open spec fn admits<O: OpList, R: StepRule<O>>(t: Terms<R>, q: ReqInput) -> bool {
    &&& t.rule.admits_ok(q)
    &&& input_fits(t.form, q)
    &&& t.rule.max_steps(q) + t.rule.width() - 1 <= t.places
}

} // verus!
