//! The operators of a decoder model, including the choice of the next token: what each computes
//! over the real numbers, and which results of a kernel are acceptable. Every operator is an
//! [`OpSpec`](coral_graph_ir::plugin::op::OpSpec) with its sizes in its attribute words, so it has
//! no value for a tensor of another length.
//!
//! | id | words | inputs |
//! |---|---|---|
//! | `coral/input` | slot | none: a client leaf |
//! | `coral/weight` | index, elements | none: a tensor of the checkpoint |
//! | `coral/lookup` | places, rows, width | row numbers; table |
//! | `coral/lookup-rows` | places, rows, width, from | row numbers; the rows `from` .. `from + rows` of a table |
//! | `coral/lookup-or-auxiliary` | rows, width, numerator, denominator, auxiliary, format | a row number; table; `auxiliary` rows of `width`, or none |
//! | `coral/matmul` | places, out, in, format | rows of `in`; weight, `out` rows of `in` |
//! | `coral/rms-norm` | places, width, epsilon as numerator and denominator, format | rows of `width`; weight |
//! | `coral/rms-norm-plus-one` | as `coral/rms-norm` | rows of `width`; weight, stored as its distance from 1 |
//! | `coral/add` | length, count, format | `count` tensors |
//! | `coral/slice` | rows, columns, first, count | one tensor |
//! | `coral/repeat-slice` | width, start, length, times | one tensor |
//! | `coral/concat` | places, then one width an input | one tensor a width |
//! | `coral/section-slice` | rows, columns, then a section's width, first and count, for each section | one tensor |
//! | `coral/section-concat` | rows, columns, inputs, then a section's width and each input's count, for each section | one tensor an input |
//! | `coral/gated-silu`, `coral/gated-gelu-tanh` | length, format | gate; up |
//! | `coral/gated-sigmoid` | gates, each, format | gates; `each` values a gate |
//! | `coral/rope-cos`, `coral/rope-sin` | places, dim, theta, scaled, factor, low, high, original, format | positions |
//! | `coral/rotate` | places, heads, dim, format | rows of `heads` x `dim`; cosines; sines |
//! | `coral/turn-cos`, `coral/turn-sin` | places, half, format | positions; `half` frequencies |
//! | `coral/yarn-frequency` | dim, theta, factor, fast, slow, original, format | none: what a pinned file is tested against |
//! | `coral/rotate-pairs` | places, heads, dim, format | rows of `heads` x `dim`; `dim / 2` cosines; as many sines |
//! | `coral/attention` | places, heads, kv_heads, dim, mask, window, skip, format | queries; keys; values; marks when `skip` is 1 |
//! | `coral/attention-scaled` | as `coral/attention`, and the number whose root divides the scores | as `coral/attention` |
//! | `coral/attention-rows` | rows, places, heads, kv_heads, dim, format | `rows` rows of queries; keys; values |
//! | `coral/scale` | length, numerator, denominator, format | one tensor |
//! | `coral/affine` | length, factor, less, over, format | one tensor |
//! | `coral/swap-axes` | `a`, `b`, `c`, `d` | `a` x `b` x `c` runs of `d` |
//! | `coral/layer-norm` | places, width, epsilon as numerator and denominator, format | rows of `width`; weight; bias |
//! | `coral/gelu-tanh` | length, format | one tensor |
//! | `coral/mean-rows` | groups, count, width, format | `groups` groups of `count` rows of `width` |
//! | `coral/expert-choice` | experts, chosen, score, groups, kept | logits; a bias an expert when `score` is 1 |
//! | `coral/expert-weights` | experts, chosen, score, normalized, factor as numerator and denominator, format | logits; the chosen experts' numbers |
//! | `coral/block-choice` | heads, width, block, chosen, group | queries; a weight a head; codes and scales, one of each a closed block |
//! | `coral/block-choice-part` | those of `coral/block-choice`, then each, parts, part | those of `coral/block-choice` |
//! | `coral/choice-of-parts` | parts, chosen | each part's result |
//! | `coral/block-scores` | heads, width, block, group, run, parts, part, places | those of `coral/block-choice` |
//! | `coral/entries-of-part` | run, parts, part, places | the codes or the scales of `coral/block-choice` |
//! | `coral/choice-by-scores` | parts, chosen, run, places | each part's scores, and its count last |
//! | `coral/routed-choice` | experts, chosen | logits; a bias an expert |
//! | `coral/routed-weights` | experts, chosen, factor as numerator and denominator, format | logits; the chosen experts' numbers |
//! | `coral/expert-product` | experts, chosen, in, out, own, from, count, parts, format | a row, or one a chosen expert; their numbers; `parts` weights |
//! | `coral/expert-sum` | chosen, width, format | weights; rows of `width` |
//! | `coral/mla-attend-latent` | places, heads, nope, rope, latent, value, gain as numerator and denominator, format | queries in two parts; weight; latents; keys' part with position |
//! | `coral/conv-step` | channels, taps, format | state or none; inputs; weight, `channels` rows of `taps + 1` |
//! | `coral/conv-shift` | channels, taps | state or none; inputs |
//! | `coral/gated-delta` | heads, v_heads, key, value, epsilon as numerator and denominator | state or none; row; write gate; forget gate; its rate and bias |
//! | `coral/gated-delta-read` | heads, v_heads, key, value, epsilon as numerator and denominator, format | state; row |
//! | `coral/sample` | vocab | logits; seven settings words; position |
//! | `coral/first-largest` | vocab | logits |
//! | `coral/feed-word` | vocab | the token in the input leaf; the output of the step before, or none |
//!
//! **The token choice refuses what the settings forbid.** Outside greedy decoding, `coral/sample`
//! ([`sample`]) accepts only a token that the kernel's cuts may keep: top-k exactly, and top-p and
//! min-p up to the band `sample_cut_band`. The band is `2^-15`, one over
//! [`sample::SAMPLE_CUT_BAND_INVERSE`], a tested constant. A token that top-p or min-p excludes by
//! more than the band is never an acceptable result. Which of the allowed tokens is drawn, and how
//! likely each is, is not stated.
//!
//! A tensor holds `places` rows one after another ([`places`]). `format` names the number format in
//! which the result is stored. How close a kernel's result must come to the exact one is a rule of
//! the tests (`tools/coral-oracle`), and no operator states it.
//!
//! `meaning_exec` returns the digest of the text of an operator's `exact` and `class`, of its
//! `decides` where it chooses, and of every definition that they reach. `cargo coral meanings`
//! prints the digest, and with `--check` it refuses a `meaning_exec` that returns another one.
//! After a change of a meaning, copy the new digest from there.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate (publish.py checks
// this guard).
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod activation;
pub mod affine;
pub mod angles;
pub mod attention;
pub mod attention_rows;
pub mod attention_scaled;
pub mod bound_examples;
pub mod choice;
pub mod choice_by_scores;
pub mod choice_in_parts;
pub mod choice_names;
pub mod copy;
pub mod cost;
pub mod examples;
pub mod experts;
pub mod feed_token;
pub mod first_largest;
pub mod gate;
pub mod gated;
pub mod gelu;
pub mod layer_norm;
pub mod leaf;
pub mod linear;
pub mod lookup_or_auxiliary;
pub mod lookup_rows;
pub mod mean_rows;
pub mod mla;
pub mod moves;
pub mod norm;
pub mod norm_plus_one;
pub mod operators;
pub mod places;
pub mod recurrent;
pub mod rotate;
pub mod routed;
pub mod sample;
pub mod scale;
pub mod sections;
pub mod swap_axes;
mod witness;
