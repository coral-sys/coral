//! Coral discrete block diffusion: the model as data. Plain Rust and untrusted. The crate names no
//! vendor and no kernel. The decode plugin in `std/decode/rules` (`block`) defines what the model's
//! own ops mean, its step rule and what a client is promised.
#![forbid(unsafe_code)]

pub mod graph;
