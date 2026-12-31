//! The contracts of the server on FP8 weights without draft tokens.
use coral_kernel_h100::catalog::by_vocab::vocab_248320 as shared;
use coral_kernel_h100::catalog::by_vocab::vocab_248320_fp8::*;
use coral_kernel_h100::catalog::by_vocab::{by_most_rows, catalog_of, wide, NamedEntries};
use coral_kernel_h100::places::{
    checked as checked_for, EntrySteps, EMITTING_AND_PIECES, FP8_ATTENTION, FP8_EXPERTS, FP8_NORM,
    FP8_PRODUCT_IN_2, FP8_PRODUCT_IN_3, FP8_PRODUCT_OUT, FP8_RUNS, ONE_GPU, ONE_GPU_DECODE,
};
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::kernel::KernelCatalogWire;

/// The contracts, each by its name with its entries at the step sizes of `choice`. A row that
/// several products read is rounded before the first of them.
#[must_use]
pub fn by_contract(choice: KernelChoice<'_>) -> NamedEntries {
    let every = ONE_GPU.among(choice);
    // Those with a gather of the rows that give a token.
    let emitting = EMITTING_AND_PIECES.among(choice);
    let a_token_each = ONE_GPU_DECODE.among(choice);
    // Those whose attention has a request's keys in one part.
    let one_part = EntrySteps::kernel(FP8_ATTENTION, "flash_rows").among(choice);
    vec![
        ("feed", shared::feed::entries(every)),
        ("embed", shared::embed::entries(every)),
        ("norm", shared::norm::entries(every)),
        // Both compute the same. In front of a layer's products their weight is cut, and they read
        // the scales group by group; the router goes before the experts, which read them row by
        // row.
        (
            "add_norm_rounded",
            for_readers(add_norm_rounded::entries(every), "coral/slice", &[]),
        ),
        (
            "add_norm_rounded_by_row",
            for_readers(
                add_norm_rounded_by_row::entries(every),
                "coral/matmul",
                &[1, 256],
            ),
        ),
        ("fp8_row", fp8_row::entries(every)),
        ("fp8_recurrent_in", fp8_recurrent_in::entries(choice)),
        (
            "fp8_recurrent_in_many",
            fp8_recurrent_in_many::entries(choice),
        ),
        ("recurrent_rates", recurrent_rates::entries(every)),
        ("conv_step", conv_in_place::entries(a_token_each)),
        (
            "gated_delta_step",
            gated_delta_in_place::entries(a_token_each),
        ),
        ("conv_runs", conv_runs::entries(choice)),
        ("gated_delta_runs", gated_delta_runs::entries(choice)),
        ("recurrent_norm", recurrent_norm::entries(choice)),
        ("fp8_attention_in", fp8_attention_in::entries(choice)),
        (
            "fp8_attention_in_many",
            fp8_attention_in_many::entries(choice),
        ),
        ("norm_rotary", shared::norm_rotary::entries(every)),
        ("kv_write", shared::kv_write::entries(every)),
        (
            "flash_split",
            flash_split::entries(choice).map(by_most_rows),
        ),
        ("flash_rows", shared::flash_rows::entries(one_part)),
        ("attention_gate", shared::attention_gate::entries(every)),
        ("fp8_gated", wide(fp8_gated::entries(every), 4096)),
        ("fp8_layer_out", fp8_layer_out::entries(choice)),
        ("fp8_layer_out_many", fp8_layer_out_many::entries(choice)),
        ("add_norm", shared::add_norm::entries(every)),
        ("router_logits", router_logits::entries(every)),
        ("router_bf16", shared::router_bf16::entries(every)),
        ("folded_experts_fp8", folded_experts_fp8::entries(choice)),
        (
            "folded_sorted_experts_fp8",
            folded_sorted_experts_fp8::entries(choice),
        ),
        (
            "folded_many_experts_fp8",
            folded_many_experts_fp8::entries(choice),
        ),
        ("head_rows", shared::head_rows::entries(emitting)),
        ("logits", logits::entries(emitting)),
        ("sampler", shared::sampler::entries(emitting)),
        ("every_logits", every_logits::entries(a_token_each)),
        (
            "every_sampler",
            shared::every_sampler::entries(a_token_each),
        ),
    ]
}

/// **The choice of the server without draft tokens, checked as this crate compiles**: which kernel
/// runs at its step sizes where several are right.
#[must_use]
pub const fn checked(choice: KernelChoice<'static>) -> KernelChoice<'static> {
    checked_for(
        choice,
        &[
            &FP8_PRODUCT_IN_2.kernels,
            &FP8_PRODUCT_IN_3.kernels,
            &FP8_PRODUCT_OUT.kernels,
            &FP8_EXPERTS.kernels,
            &FP8_RUNS.kernels,
            &FP8_NORM.kernels,
            &FP8_ATTENTION.kernels,
        ],
    )
}

/// The catalog for a plan of each step size of `choice`. The plan builder refuses a size that no
/// kernel has, by that size. A contract whose text has a fault has no entry here; a test names it.
#[must_use]
pub fn catalog_for(choice: KernelChoice<'_>) -> KernelCatalogWire {
    catalog_of(1, choice.classes, by_contract(choice))
}
