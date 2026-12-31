//! The traits a plugin implements so that a deployment's tables have a meaning, beside the op
//! families and the rewrite laws of `graph/ir`: a number format ([`codec::CodecSpec`]) and a decode
//! rule ([`decode::DecodeSpec`]). A root links plugins as type-level lists (`graph/ir`'s `IdList`)
//! and joins them in one [`Library`], which `verify_plan` calls. No list is central: an id is
//! looked up in the lists the root wrote.
pub mod codec;
pub mod decode;
pub mod kernels;
pub mod library;
pub mod links;

pub use library::{Library, Plugins};
