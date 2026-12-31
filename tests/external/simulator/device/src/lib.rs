//! **A simulated device that anybody could write outside Coral**: its memory, its queues and its
//! order of work, behind Coral's public backend traits. Work that is handed over stays pending. It
//! runs later, one step at a time, and a seed picks each next step among all that the queues and
//! the waits allow.
//!
//! **Nothing in this crate is proved.** It is plain Rust: it calls Coral's record functions itself,
//! and no checker holds its calls against the contracts of the traits. What Verus proves is the
//! memory and the wait order that it runs on, and the holders of the tokens
//! (`external-simulator-client`).
//!
//! [`machine`] is the device, [`backend`] the traits over it, and [`session`] opens a session on it
//! as a server's start does.
#![forbid(unsafe_code)]

pub mod backend;
pub mod kernels;
pub mod machine;
pub mod session;
