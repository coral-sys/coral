//! The proof of `theorem_serve` from `lemma_compose`, `lemma_carry`, `lemma_physical_safety` and
//! `theorem_serialization`, and facts about its conclusion (`serve_holds`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
pub mod named_holds;
pub mod window;
pub mod env_facts;
pub mod loads_agree;
pub mod pre;
pub mod serve_step;
pub mod serve_proof;
pub mod serve_holds;
pub mod calls_ran;
pub mod inputs_there;
pub mod points;
