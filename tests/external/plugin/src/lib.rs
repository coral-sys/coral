//! A third party's plugins, built and proved against Coral's public names only: two step rules
//! ([`rule`], [`one_answer`]), an operator ([`leaky_relu`]) and a number format ([`half`]).
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod half;
pub mod leaky_relu;
pub mod one_answer;
pub mod rule;
