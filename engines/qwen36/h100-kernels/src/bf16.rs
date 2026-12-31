//! The contracts of the server on 16-bit weights, on one GPU.
use coral_kernel_h100::catalog::by_vocab::vocab_248320::*;
use coral_kernel_h100::catalog::by_vocab::{catalog_of, widest_last, NamedEntries};
use coral_kernel_h100::places::{EMITTING_AND_PIECES, IN_PIECES, ONE_GPU, ONE_GPU_DECODE};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};

/// The contracts, each by its name with its entries at the step sizes `sizes`; one that has none of
/// them has no entry. No plan takes the experts and the shared expert apart, since [`folded`]
/// covers them.
#[must_use]
pub fn by_contract(sizes: &[BatchBucketWire]) -> NamedEntries {
    let every = ONE_GPU.among(sizes);
    // Those with a gather of the rows that give a token.
    let emitting = EMITTING_AND_PIECES.among(sizes);
    let a_token_each = ONE_GPU_DECODE.among(sizes);
    // Those whose recurrent layers go on from a request's row before, and whose attention has
    // several rows a request.
    let pieces = IN_PIECES.among(sizes);
    vec![
        ("feed", feed::entries(every)),
        ("embed", embed::entries(every)),
        ("norm", norm::entries(every)),
        ("recurrent_in", recurrent_in::entries(every)),
        ("recurrent_rates", recurrent_rates::entries(every)),
        ("conv_step", conv_step::entries(a_token_each)),
        ("gated_delta_step", gated_delta_step::entries(a_token_each)),
        ("conv_runs", conv_runs::entries(pieces)),
        ("gated_delta_runs", gated_delta_runs::entries(pieces)),
        ("recurrent_norm", recurrent_norm::entries(every)),
        ("attention_in", attention_in::entries(every)),
        ("norm_rotary", norm_rotary::entries(every)),
        ("kv_write", kv_write::entries(every)),
        ("split_kv", split_kv::entries(a_token_each)),
        ("flash_rows", flash_rows::entries(pieces)),
        ("attention_gate", attention_gate::entries(every)),
        ("layer_out", layer_out::entries(every)),
        ("add_norm", add_norm::entries(every)),
        ("router_logits", router_logits::entries(every)),
        ("router_bf16", router_bf16::entries(every)),
        ("few_rows_experts_034", few_rows_experts_034::entries(sizes)),
        ("shared_gate_up", shared_gate_up::entries(every)),
        ("silu_and_mul", silu_and_mul::entries(every)),
        ("shared_down", shared_down::entries(every)),
        ("shared_gate", shared_gate::entries(every)),
        ("shared_expert_add", shared_expert_add::entries(every)),
        ("head_rows", head_rows::entries(emitting)),
        ("logits", logits::entries(emitting)),
        ("sampler", sampler::entries(emitting)),
        ("every_logits", every_logits::entries(a_token_each)),
        ("every_sampler", every_sampler::entries(a_token_each)),
    ]
}

/// The catalog for a plan of each of `classes`: the contracts of [`by_contract`], and [`folded`].
/// The plan builder refuses a size that no kernel has, by that size. A contract whose text has a
/// fault has no entry here; a test names it.
#[must_use]
pub fn catalog_for(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    let sizes = &widest_last(classes);
    let mut all = by_contract(sizes);
    all.push(("folded_experts", folded(sizes)));
    catalog_of(1, classes, all)
}
