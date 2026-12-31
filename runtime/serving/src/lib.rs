//! coral-runtime-serving: verified startup and the session, generic over the target and the plugin
//! library. A checked root crate makes them concrete for plain Rust (`engines/shared` or
//! `engines/<model>/<card>-session`). No function here has a precondition that a root would have to
//! meet.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod claim;
mod convert;
mod digest;
mod forever;
mod guarded;
mod intake;
mod names;
mod not_started;
pub mod opened;
mod picks;
mod refused;
mod running;
mod says;
mod seam;
mod session;
mod start;
mod stream;
mod wire_specs;

#[cfg(verus_keep_ghost)]
pub use convert::{
    chunk_of, codec_of, end_of, reads_as, item_of_wire, kind_of, lemma_items_told_apart,
    lemma_requests_told_apart, refusal_of, request_of, same_item, same_tensor, same_tensors,
    tensor_of, tensors_of,
};
pub use coral_runtime_plugin::plugin::close::Closed;
/// What a root's witness wraps: that somebody looked at the trusted records of a session's devices
/// ([`RunningSession::claim_for_stream`]).
pub use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
// What a root says of its requests' rows. A root uses no crate of the core, so this crate hands on
// the four words of the claim that it needs: these two, and `ReqId` and `ReqInput` below.
pub use coral_spec::model::value::{WordKindData, TensorCodec};
// What a root's contracts say of a request and of its output.
#[cfg(verus_keep_ghost)]
pub use {
    coral_runtime_plugin::plugin::StreamItem,
    coral_tcb::digest::{spec_file_digest, spec_sha256},
};
#[cfg(verus_keep_ghost)]
pub use coral_spec::serving::request::{ReqId, ReqInput};
// What a stream's client read, as the release claim says it.
#[cfg(verus_keep_ghost)]
pub use coral_spec::serving::session::ItemV;
pub use digest::{built_for_avx2, file_digest, sha256};
pub use guarded::Guarded;
pub use intake::{Intake, PendingAnswer};
// What the running session's contracts say of names, the step schema's shape, answers and failures,
// and the lemmas that open it.
#[cfg(verus_keep_ghost)]
pub use names::{
    err_as, fault_as, leave_of, lemma_err, lemma_errs_told_apart, lemma_fault, lemma_leave,
    lemma_let_in, lemma_lists, lemma_lists_told_apart, lemma_names, lemma_names_told_apart,
    lemma_shape, let_in_as, readback_of, readbacks_of, readout_of, readouts_of, req_of, shape_as,
    step_of, why_of,
};
#[cfg(verus_keep_ghost)]
pub use running::{
    clients_kept, close_result_as, done_result_as, over_result_as, rules_are, optional_shape_as,
    optional_fault_as,
};
#[cfg(verus_keep_ghost)]
pub use running::passes::{execution_result_as, run_as, word_as};
/// The requests that are served, by request slot.
pub use coral_runtime_session::execution_state::checked_execution::active_requests::ServedActiveRequests;
/// What the checked root allows a session on more than one GPU.
pub use coral_runtime_session::execution_state::several::MultiGpuLimits;
/// What a root picks for its server.
pub use picks::{LibraryOf, RootPicks};
// With what a root writes its list of the kinds of state, for the same reason.
pub use coral_graph_ir::plugin::list::Cons;
pub use running::RunningSession;
/// Which refusals the end of a record in flight can lift: such a one is told as `Busy` while a
/// record is in flight.
#[cfg(verus_keep_ghost)]
pub use running::batch_session::{lifted_by_a_wait, stop_as};
#[cfg(verus_keep_ghost)]
pub use seam::lemma_engine_says;
pub use session::ServingSession;
pub use refused::TargetNotOpened;
pub use start::{page_sizes, NotStarted};
#[cfg(verus_keep_ghost)]
pub use start::{longest_fits, rows_of, windows_said};
pub use stream::RequestStream;
