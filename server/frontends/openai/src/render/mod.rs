//! **Response bytes**: the bodies the frontend writes back for a request. The transport writes the
//! head that each body's [`errors::Head`] names.
//! - [`json`]: decimal numbers and JSON string escaping.
//! - [`completion`] and [`chat`]: the completion and chat bodies, whole and streamed.
//! - [`errors`]: the error, health, model list and metrics bodies, and the head type.
//! - [`finish`]: how a reply ends, from the stream's end and what it delivered.
//! - [`utf8`]: token bytes released as whole characters.
pub mod chat;
pub mod completion;
pub mod errors;
pub mod finish;
pub mod json;
pub mod utf8;
