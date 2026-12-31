//! **The ISA listings of pinned code objects** (`tools/offline/`, untrusted):
//! what a pinned CUDA image evaluates on the special-function unit and the walk behind its `pdl`
//! line ([`sass`]), and the cross-GPU synchronization of a pinned MI210 program image
//! ([`gcn_sync`]). Each listing is generated from the vendor disassembler's text, never written by
//! hand (`coral-sass-listing` writes a SASS listing from the pinned image's dump). They are checked
//! on the CPU.
//!
//! The crate is pure Rust, zero `unsafe`, zero proofs. A wrong result can only make a check refuse
//! a build, never weaken Coral's top theorem (each kernel's numeric accuracy is trusted and tested,
//! never proved).
//!
//! | Module | Role |
//! | --- | --- |
//! | [`gcn_sync`]   | the cross-GPU synchronization listing of a pinned MI210 program image (per kernel: system-scope fences, release stores, acquire loads, atomics, sleeps) and its check against the kernel lists of a two-GPU assumption |
//! | [`sass`]       | the SASS listing of a pinned CUDA image's entry (MUFU operations, subroutine calls, the logf fingerprint) and the evidence for its `pdl` manifest line ([`sass::pdl`], binary `coral-sass-pdl`) |
#![forbid(unsafe_code)]

pub mod gcn_sync;
pub mod sass;
