//! The forward of each new model as its authors' code computes it, written out by hand over tiny
//! sizes and fixed weights: the words and logits that the model's graph and its plans are compared
//! with. A forward uses no graph, operator, kernel or configuration reader of Coral's, so it can
//! say that one of them is wrong.
pub mod gemma3;
pub mod published;
pub mod siglip;
