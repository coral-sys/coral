//! The numbers of a test's batch, counted as the session counts them: a row at a time, by the
//! engine's own [`BatchNumbers::add`].
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use vstd::prelude::Ghost;

/// The numbers of the rows of `batch`.
pub fn most_of(batch: &Batch) -> BatchNumbers {
    let mut most = BatchNumbers {
        requests: batch.requests.len(),
        ..BatchNumbers::none()
    };
    batch
        .requests
        .iter()
        .for_each(|r| most.add(r, Ghost::assume_new()));
    most
}
