//! Proof of `crate::optimization::eval::lemma_derive_clean_exact`, and of its existence form.
//! `exact` has the opaque premises and the window lemmas; `exact2` the images and one step lemma
//! per node kind; `exact3` the laws and the statement's proof; `exists` the existence form.
pub mod exact;
pub mod exact2;
pub mod exact3;
pub mod exists;
