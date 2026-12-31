//! **Which step an output belongs to**, read off its place, for a proof in another crate
//! (`output_at` is closed there): what follows from `reads::output_at`, for a record of batched
//! requests and for a record of one request.
#[cfg(verus_keep_ghost)]
use super::reads::output_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{output_count_before, gives, output_step};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// In a record of one batched request, output `i` is that request's `i`-th. A batched request of
/// one step has at most one output, and it is of that step.
pub proof fn lemma_output_of_one_row(kind: SubmittedAs, i: int, s: StepId)
    requires
        output_at(kind, i, s),
        kind matches SubmittedAs::Tokens(b) && b.requests@.len() == 1,
    ensures
        gives(kind->Tokens_0, 0, i) && s == output_step(kind->Tokens_0, 0, i),
        kind->Tokens_0.requests@[0].count == 1 && kind->Tokens_0.requests@[0].outputs_inside() ==> i
            == 0 && s.0 == kind->Tokens_0.requests@[0].first,
{
    let b = kind->Tokens_0;
    let (x, j) = choose|x: int, j: int| #[trigger]
        gives(b, x, j) && output_count_before(b, x) + j == i && s == output_step(b, x, j);
    assert(x == 0 && output_count_before(b, 0) == 0);
}

/// In a record of batched requests, output `i` is output `x.1` of the batched request with batch
/// index `x.0`, after the outputs of the batched requests before it, and it is of that output's
/// step.
pub proof fn lemma_output_of_rows(kind: SubmittedAs, i: int, s: StepId) -> (x: (int, int))
    requires
        output_at(kind, i, s),
        kind is Tokens,
    ensures
        gives(kind->Tokens_0, x.0, x.1) && output_count_before(kind->Tokens_0, x.0) + x.1 == i && s
            == output_step(kind->Tokens_0, x.0, x.1),
{
    let b = kind->Tokens_0;
    choose|x: int, j: int| #[trigger]
        gives(b, x, j) && output_count_before(b, x) + j == i && s == output_step(b, x, j)
}

/// In a record of one request, the only output is output 0, and it is of the step that the record
/// runs after the request's input.
pub proof fn lemma_output_of_last(kind: SubmittedAs, i: int, s: StepId)
    requires
        output_at(kind, i, s),
        kind is OneRequest,
    ensures
        i == 0 && kind->OneRequest_last_step.last == Some(s),
{
}

/// Neither a load record nor an update of the block table gives an output.
pub proof fn lemma_output_not_of_load(kind: SubmittedAs, i: int, s: StepId)
    requires
        output_at(kind, i, s),
    ensures
        !(kind is Load) && !(kind is Update),
{
}

} // verus!
