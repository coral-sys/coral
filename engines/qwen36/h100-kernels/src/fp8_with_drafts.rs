//! The contracts of the server that tries draft tokens on the FP8 checkpoint, and of its draft
//! model's passes. A step in which each request has draft tokens has kernels of its own for the
//! recurrent layers, which keep a state after each of them, and for the attention; the others have
//! those of the server without.
use coral_kernel_h100::catalog::by_vocab::vocab_248320 as shared;
use coral_kernel_h100::catalog::by_vocab::vocab_248320_fp8 as plain;
use coral_kernel_h100::catalog::by_vocab::vocab_248320_fp8_speculative as own;
use coral_kernel_h100::catalog::by_vocab::{by_most_rows, catalog_of, wide, NamedEntries};
use coral_kernel_h100::places::{
    EntrySteps, DRAFT_ATTENTION, DRAFT_DELTA_RULE, EMITTING_AND_PIECES, FP8_ATTENTION, FP8_EXPERTS,
    FP8_NORM, FP8_PIECES, FP8_PRODUCT_IN_2, FP8_PRODUCT_IN_3, FP8_PRODUCT_OUT, FP8_RUNS,
    KEPT_PICKS, ONE_GPU, ONE_GPU_DECODE, ONE_GPU_MIXED,
};
use coral_plan_schema::family::{BatchBucketRange, BatchBucketSet, KernelChoice};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};

/// The rows that a step which verifies draft tokens has for each request: its last token and three
/// draft tokens. One request may have up to nine of the rows (`STEP` of `recurrent_drafts.rs`).
const WITH_DRAFTS: u64 = 4;

/// Whether each request of a step of the size `of` has draft tokens. A step with a prompt has a
/// token of each other request.
pub const fn has_drafts(of: BatchBucketWire) -> bool {
    of.tokens == of.requests * WITH_DRAFTS
}

/// The choice of an application by what a step has: which kernels it takes, and its step sizes,
/// `all` of them and some.
struct ByDrafts<'a> {
    preferences: &'a [(&'static str, BatchBucketRange)],
    all: Vec<BatchBucketWire>,
    /// Those with draft tokens.
    drafts: Vec<BatchBucketWire>,
    /// The others.
    without: Vec<BatchBucketWire>,
    /// Those of them with prompts beside which other requests submit draft tokens.
    beside: Vec<BatchBucketWire>,
    /// Those of them where none does.
    alone: Vec<BatchBucketWire>,
}

impl<'a> ByDrafts<'a> {
    fn of(
        all: &[BatchBucketWire],
        preferences: &'a [(&'static str, BatchBucketRange)],
    ) -> ByDrafts<'a> {
        let (drafts, without): (Vec<_>, Vec<_>) = all.iter().partition(|c| has_drafts(**c));
        let choice = KernelChoice {
            classes: &without,
            preferences,
        };
        let beside = EntrySteps::kernel(FP8_PIECES, "pieces beside draft tokens")
            .among(choice)
            .sizes();
        let alone = without.iter().copied().filter(|c| !beside.contains(c));
        ByDrafts {
            alone: alone.collect(),
            preferences,
            all: all.to_vec(),
            drafts,
            without,
            beside,
        }
    }

    /// The choice at `sizes`, which are some of these.
    fn at<'s>(&self, sizes: &'s [BatchBucketWire]) -> KernelChoice<'s>
    where
        'a: 's,
    {
        KernelChoice {
            classes: sizes,
            preferences: self.preferences,
        }
    }

    /// The sizes by how many tokens emit: those for which the plain server's list of the head's
    /// builds has rows, and those with more. The head runs on every row of a step with draft
    /// tokens, and beside a piece on up to 128.
    fn by_picks(&self) -> (Vec<BatchBucketWire>, Vec<BatchBucketWire>) {
        let drafts = self.drafts.iter().filter(|c| c.tokens > KEPT_PICKS as u64);
        let many: Vec<_> = drafts.chain(&self.beside).copied().collect();
        let few = self.all.iter().copied().filter(|c| !many.contains(c));
        (few.collect(), many)
    }

    /// The sizes of the draft model's passes behind these steps: over all rows of the model's step,
    /// then with one row a request that gets a draft token. A step with a row for each of 32
    /// requests and a later pass over 32 are one size.
    fn passes(&self) -> ByDrafts<'a> {
        let mut out: Vec<BatchBucketWire> = vec![];
        for c in &self.all {
            let later = BatchBucketWire {
                tokens: c.requests,
                ..*c
            };
            if !self.all.contains(&later) && !out.contains(&later) {
                out.push(later);
            }
        }
        out.extend(self.without.iter().chain(&self.drafts));
        ByDrafts::of(&out, self.preferences)
    }
}

/// The least rows of a step whose experts run in two products of our own. Below it vLLM's kernel
/// stands.
const LONG_STEP: u64 = 8_192;

/// Those of `all` for which there is a step, and those with a fault.
fn with_a_step(mut all: NamedEntries) -> NamedEntries {
    all.retain(|(_, entries)| entries.as_ref().map_or(true, |all| !all.is_empty()));
    all
}

/// The contracts of a step, in the order of the model's graph: those of the server without draft
/// tokens at this one's steps, with its own for the store of states, and beside them those that
/// keep a state after each draft token and attend over draft tokens. A token goes from step to step
/// by the host here, so `feed` is not among them.
#[must_use]
pub fn by_contract(choice: KernelChoice<'_>) -> NamedEntries {
    let s = &ByDrafts::of(choice.classes, choice.preferences);
    let all = s.at(&s.all);
    let without = s.at(&s.without);
    let drafts = s.at(&s.drafts);
    let every = ONE_GPU.among(all);
    // Those with a gather of the rows that give a token.
    let emitting = EMITTING_AND_PIECES.among(all);
    let a_token_each = ONE_GPU_DECODE.among(all);
    let (alone, beside) = (s.at(&s.alone), s.at(&s.beside));
    let (long, others): (Vec<BatchBucketWire>, Vec<BatchBucketWire>) =
        s.all.iter().partition(|c| c.tokens >= LONG_STEP);
    let (few, many) = s.by_picks();
    // The head, where more rows give a token than its first list of builds goes up to, takes its
    // build from the longer one.
    let logits = plain::logits::entries(EMITTING_AND_PIECES.among(s.at(&few)))
        .and_then(|few| Ok([few, own::logits_of_many::entries(s.at(&many))?].concat()));
    with_a_step(vec![
        ("embed", shared::embed::entries(every)),
        ("norm", shared::norm::entries(every)),
        (
            "add_norm_rounded",
            plain::for_readers(plain::add_norm_rounded::entries(every), "coral/slice", &[]),
        ),
        (
            "add_norm_rounded_by_row",
            plain::for_readers(
                plain::add_norm_rounded_by_row::entries(every),
                "coral/matmul",
                &[1, 256],
            ),
        ),
        ("fp8_row", plain::fp8_row::entries(every)),
        ("fp8_recurrent_in", plain::fp8_recurrent_in::entries(all)),
        (
            "fp8_recurrent_in_many",
            plain::fp8_recurrent_in_many::entries(all),
        ),
        ("recurrent_rates", plain::recurrent_rates::entries(every)),
        ("conv_step", own::conv_step::entries(all)),
        ("gated_delta_step", own::gated_delta_step::entries(all)),
        ("conv_runs", own::conv_runs::entries(alone)),
        ("conv_drafts", own::conv_drafts::entries(drafts)),
        (
            "gated_delta_runs",
            own::gated_delta_runs::entries(ONE_GPU_MIXED.among(alone)),
        ),
        (
            "gated_delta_drafts",
            own::gated_delta_drafts::entries(drafts),
        ),
        ("recurrent_norm", plain::recurrent_norm::entries(all)),
        ("fp8_attention_in", plain::fp8_attention_in::entries(all)),
        (
            "fp8_attention_in_many",
            plain::fp8_attention_in_many::entries(all),
        ),
        ("norm_rotary", shared::norm_rotary::entries(every)),
        ("kv_write", shared::kv_write::entries(every)),
        (
            "flash_split",
            plain::flash_split::entries(without).map(by_most_rows),
        ),
        ("flash_drafts", own::flash_drafts::entries(drafts)),
        (
            "flash_rows",
            shared::flash_rows::entries(
                EntrySteps::kernel(FP8_ATTENTION, "flash_rows").among(without),
            ),
        ),
        ("attention_gate", shared::attention_gate::entries(every)),
        ("fp8_gated", wide(plain::fp8_gated::entries(every), 4096)),
        ("fp8_layer_out", plain::fp8_layer_out::entries(all)),
        (
            "fp8_layer_out_many",
            plain::fp8_layer_out_many::entries(all),
        ),
        ("add_norm", shared::add_norm::entries(every)),
        ("router_logits", plain::router_logits::entries(every)),
        ("router_bf16", shared::router_bf16::entries(every)),
        (
            "folded_experts_fp8",
            plain::folded_experts_fp8::entries(all),
        ),
        (
            "folded_sorted_experts_fp8",
            plain::folded_sorted_experts_fp8::entries(all),
        ),
        (
            "folded_many_experts_fp8",
            plain::folded_many_experts_fp8::entries(s.at(&others)),
        ),
        (
            "experts_in_two_fp8",
            plain::experts_in_two_fp8::entries(s.at(&long)),
        ),
        ("head_rows", shared::head_rows::entries(emitting)),
        ("logits", logits),
        ("sampler", shared::sampler::entries(emitting)),
        ("every_logits", plain::every_logits::entries(a_token_each)),
        (
            "every_sampler",
            shared::every_sampler::entries(a_token_each),
        ),
        ("conv_beside", own::conv_beside::entries(beside)),
        (
            "gated_delta_beside",
            own::gated_delta_beside::entries(beside),
        ),
    ])
}

/// **What an application says of these kernels, checked as it compiles**: which run at its step
/// sizes where several are right. The recurrent layers and the attention have kernels of their own
/// at steps with draft tokens, and those of the server without at the others.
#[must_use]
pub const fn checked(choice: KernelChoice<'static>) -> KernelChoice<'static> {
    let mut drafts: BatchBucketSet = BatchBucketSet::NONE;
    let mut without: BatchBucketSet = BatchBucketSet::NONE;
    let mut c = 0;
    while c < choice.classes.len() {
        let of = choice.classes[c];
        if has_drafts(of) {
            drafts.add(of);
        } else {
            without.add(of);
        }
        c += 1;
    }
    choice
        .check(KEPT_PICKS as u64)
        .operation(&FP8_PRODUCT_IN_2.kernels, choice.classes)
        .operation(&FP8_PRODUCT_IN_3.kernels, choice.classes)
        .operation(&FP8_PRODUCT_OUT.kernels, choice.classes)
        .operation(&FP8_EXPERTS.kernels, choice.classes)
        .operation(&FP8_NORM.kernels, choice.classes)
        .operation(&FP8_RUNS.kernels, without.sizes())
        .operation(&FP8_PIECES.kernels, without.sizes())
        .operation(&FP8_ATTENTION.kernels, without.sizes())
        .operation(&DRAFT_DELTA_RULE.kernels, drafts.sizes())
        .operation(&DRAFT_ATTENTION.kernels, drafts.sizes())
        .end()
}

/// The catalog for a plan of each step size of `choice`. A contract whose text has a fault has no
/// entry here; a test names it.
#[must_use]
pub fn catalog_for(choice: KernelChoice<'_>) -> KernelCatalogWire {
    catalog_of(1, choice.classes, by_contract(choice))
}

/// The two contracts of the draft model that the model's steps do not have, for a server with the
/// choice `choice`. They stand in [`passes`] alone.
#[must_use]
pub fn draft_model(choice: KernelChoice<'_>) -> NamedEntries {
    let passes = ByDrafts::of(choice.classes, choice.preferences).passes();
    of_the_draft_model(passes.at(&passes.all))
}

/// The same at the sizes of its passes.
fn of_the_draft_model(choice: KernelChoice<'_>) -> NamedEntries {
    vec![
        ("draft_start", own::draft_start::entries(choice)),
        ("feed_every_row", own::feed_every_row::entries(choice)),
    ]
}

/// **The contracts of the draft model's passes** (`mtp.*`): what each pass starts from, one
/// attention layer with experts as the model's own, the last norm, the head in FP8 and the pick of
/// the largest. Its attention and its experts have FP8 weights. The checkpoint keeps `mtp.fc` in 16
/// bits (`modules_to_not_convert`): it is a part of what a pass starts from, since the attention's
/// FP8 output is a product of the same sizes, and of two entries that cover the same a plan builder
/// takes neither. The row that a pass hands on is gathered by `head_rows`. A later pass takes its
/// token from `feed`'s fourth text, which stands in place of the plain one. No recurrent layer and
/// no embedding: the network has none.
#[must_use]
pub fn passes(choice: KernelChoice<'_>) -> NamedEntries {
    let s = &ByDrafts::of(choice.classes, choice.preferences).passes();
    let all = s.at(&s.all);
    let without = s.at(&s.without);
    let drafts = s.at(&s.drafts);
    let every = ONE_GPU.among(all);
    // Those with a gather of the rows that give a token.
    let emitting = EMITTING_AND_PIECES.among(all);
    let mut out = of_the_draft_model(all);
    out.extend([
        ("norm", shared::norm::entries(every)),
        (
            "add_norm_rounded",
            plain::for_readers(plain::add_norm_rounded::entries(every), "coral/slice", &[]),
        ),
        (
            "add_norm_rounded_by_row",
            plain::for_readers(
                plain::add_norm_rounded_by_row::entries(every),
                "coral/matmul",
                &[1, 256],
            ),
        ),
        ("fp8_row", plain::fp8_row::entries(every)),
        ("fp8_attention_in", plain::fp8_attention_in::entries(all)),
        (
            "fp8_attention_in_many",
            plain::fp8_attention_in_many::entries(all),
        ),
        ("norm_rotary", shared::norm_rotary::entries(every)),
        ("kv_write", shared::kv_write::entries(every)),
        // With a request's first token: of the draft model's kept rows not all are of the request's
        // own text.
        (
            "flash_split",
            own::passes_split::entries(without).map(by_most_rows),
        ),
        ("flash_drafts", own::passes_drafts::entries(drafts)),
        // None attends from more rows: behind long steps the first pass only keeps keys and values.
        ("attention_gate", shared::attention_gate::entries(every)),
        ("fp8_gated", wide(plain::fp8_gated::entries(every), 4096)),
        ("fp8_layer_out", plain::fp8_layer_out::entries(all)),
        (
            "fp8_layer_out_many",
            plain::fp8_layer_out_many::entries(all),
        ),
        ("add_norm", shared::add_norm::entries(every)),
        ("router_logits", plain::router_logits::entries(every)),
        ("router_bf16", shared::router_bf16::entries(every)),
        (
            "folded_experts_fp8",
            plain::folded_experts_fp8::entries(all),
        ),
        (
            "folded_sorted_experts_fp8",
            plain::folded_sorted_experts_fp8::entries(all),
        ),
        (
            "folded_many_experts_fp8",
            plain::folded_many_experts_fp8::entries(all),
        ),
        ("head_rows", shared::head_rows::entries(emitting)),
        ("fp8_head", own::fp8_head::entries(all)),
        ("draft_token", own::draft_token::entries(all)),
        ("every_fp8_head", own::every_fp8_head::entries(all)),
        ("every_draft_token", own::every_draft_token::entries(all)),
    ]);
    with_a_step(out)
}

/// The catalog of [`passes`], for a plan behind each step size of `choice`, the server's. The
/// server takes it beside [`catalog_for`], the catalog of the model's steps, which has none of the
/// draft model's own contracts.
#[must_use]
pub fn catalog_of_passes_for(choice: KernelChoice<'_>) -> KernelCatalogWire {
    catalog_of(1, choice.classes, passes(choice))
}
