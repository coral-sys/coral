//! **The loader**: which bytes of the checkpoint's files are each weight's. It takes files that
//! were checked against their pinned digests
//! ([`CheckpointFile`](coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile)), and a
//! weight is a range of such a file's bytes, or several ranges one after another, so nothing about
//! how the files were read is trusted.
pub mod entry;
pub mod entry_pairs;
pub mod entry_scaled;
mod model_weights;
mod names;
pub mod places;
#[cfg(test)]
mod toy_files;
mod weights;

pub use model_weights::{check_weights, scale_index, WeightSourceFault, CheckpointWeightsRefusal};
#[cfg(verus_keep_ghost)]
pub use model_weights::{
    array_element, checkpoint_weights, lemma_element_found, lemma_elements, lemma_one_shape,
    lemma_one_tensor, lemma_place_of, lemma_places_of, lemma_source_checked, lemma_source_of_one,
    lemma_source_stored, lemma_stacked_element, lemma_tensor_at, lemma_tensor_found,
    lemma_tensor_of, lemma_weight_source, lemma_weights_from_checkpoint, source_checked,
    all_sources_checked, weights_from_checkpoint,
};
pub use names::NameIndex;
pub use weights::{find_tensor, same_words, WeightTensorRefusal};
