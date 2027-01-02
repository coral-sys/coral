//! Gemma 3 on the MI210: the same card with another model, and what holds for the two together.
//! `coral serve mi210-gemma3` serves it.
use crate::kernels;
use coral_kernel_mi210::pools::HEADS_16_8;
use coral_model_gemma3::graph::{Gemma3Window, HALVES};
use coral_planner_lm::plan::halves::{plans_on_gpus_with_steps_kept, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of, TokenModel};
use coral_server_device_mi210::CARD;
use coral_server_startup::{
    Application, BootConfig, CopyPacing, token_settings, DecodeRule, Measured, OwnHostCache,
    WithDraftTokens, WorldConfig,
};
use std::num::NonZeroU64;
use std::time::Duration;

/// The most draft tokens behind a request's last token in a step: the catalog has room for the
/// token of each.
pub(crate) const DRAFTS: u64 = 5;

/// **Gemma 3 on two MI210s**, with a store of its own for the sliding-window layers, whose old
/// pages can go. The published model has 27 billion weights, which leave one MI210 no useful room
/// for pages, so the target has no entry for one. Of the memory, the store of the window takes what
/// the request slots need and `WINDOW_KEPT` pages more, or `WINDOW_KEPT_BESIDE_HOST` with a host
/// cache; the other gets the rest, counted at the start.
pub const MI210_GEMMA3: Application = Application {
    name: "mi210-gemma3",
    card: CARD,
    model: &WithDraftTokens(Gemma3Window, DRAFTS),
    catalog: kernels::text,
    plans: |source, m, kernels, at, copies| plans(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: &[],
    outside_plugins: &[],
    config: BootConfig {
        world: WorldConfig {
            gpus: 2,
            // The start counts them, by what the two cards have: `card_memory` of
            // coral-server-device-mi210. With 66 GB of each card, less the 41 MB of the sums of two
            // cards, they are 41,646 over both beside `WINDOW_KEPT_BESIDE_HOST`, and 38,984 beside
            // `WINDOW_KEPT`, of which one request, its prompt and its answer, takes up to 8,192.
            max_pages: None,
            page_rows: HEADS_16_8.PAGE as u64,
            max_in_flight_batches: 1,
            recurrent_states: None,
            window_kept_pages: Some(WINDOW_KEPT),
            // **The start by itself is the one that was judged beside vLLM** on 28 December 2026:
            // 188 GB of the host's memory for chats that rest, pinned on the memory node of the
            // GPUs. A host with less gets fewer of the pages that keep the whole text, down to
            // 36,000 (75 GB with the window's): a play of 24 users with these, whose store stood
            // full for minutes, kept every chat's text. That needs the old pages behind the windows
            // to leave while long prompts are read (`window_releases.rs` of coral-test-plans is red
            // without it). With less than that it gets none.
            host_cache_pages: OwnHostCache {
                most: &[122_000, TWO_WINDOWS],
                least: &[36_000, TWO_WINDOWS],
                window_kept_pages: Some(WINDOW_KEPT_BESIDE_HOST),
            },
            prompt_ends_offloaded: true,
            tokens_per_host_state: None,
        },
        rules: &[DecodeRule {
            id: SAMPLE_ONE,
            vocab: vocab_of,
            settings: token_settings,
        }],
        // Its longest step, 2,432 rows, took 0.77 s on two cards: the limit of Llama's target.
        step_limit_secs: 60,
    },
    // Startup does not ask for this measurement. Each half of Gemma's attention over all tokens and
    // over the last 1,024: right kernels were held against one unit and 5/1024 of the terms on two
    // texts of 2,048 tokens, in calculation.
    policy: || Box::new(coral_gemma3_mi210_policy::GemmaText::default()),
    measured: Measured {
        // MEASURED on two MI210s, at the end of 17 loads: a page cost the scheduler's thread 59 to
        // 164 us, half of the loads under 71, and the card 6 to 109, half of them under 18.
        initial_copy_pacing: CopyPacing {
            pages: 64,
            page_time: Duration::from_micros(90),
        },
        draft_prior: Some(&DRAFT_PRIOR),
        side_by_side_tokens: 0,
    },
};

const _: () = assert!(MI210_GEMMA3.config.right_for(&MI210_GEMMA3.card));

/// How often draft tokens from a request's own text were accepted with this model's tokenizer:
/// **counted on 24 recorded coding sessions** in Gemma's chat form, 1,059 answers of 189,781
/// tokens, by a look-up beside the recorded answers, without a GPU. It counts as 50 submitted draft
/// tokens at each place, as Llama's target has it: that number was not measured with this model.
const DRAFT_PRIOR: coral_server_startup::AcceptancePrior = coral_server_startup::AcceptancePrior {
    drafter: &[],
    rates: [
        [0.25, 0.12, 0.06, 0.04, 0.03],
        [0.43, 0.24, 0.17, 0.12, 0.09],
        [0.54, 0.37, 0.26, 0.19, 0.15],
        [0.68, 0.48, 0.36, 0.28, 0.23],
        [0.74, 0.58, 0.47, 0.40, 0.35],
        [0.83, 0.72, 0.64, 0.58, 0.53],
        [0.90, 0.82, 0.75, 0.70, 0.67],
        [0.95, 0.91, 0.88, 0.85, 0.83],
        [0.94, 0.89, 0.85, 0.81, 0.77],
    ],
    submitted: 50.0,
};

/// The pages of the sliding-window store beside those of the 32 request slots: **a choice**. The
/// two stores share what the plans leave of a card's 66 GB, and a page of the sliding-window store
/// takes as much as 5.2 of the others, as 52 of the 62 layers have the window. So each page here is
/// a shared beginning kept longer, against five pages of long requests. Fewer cost shared
/// beginnings. A chat's beginning ends with 64 of these pages, and with too few of them it is read
/// again though the other store still has it: of the text that a question shares with those before
/// it, on recorded coding sessions, 24 chats at once, starts with 1,024 found all in five plays and
/// lost up to 23 % in three of four others, and with 512 up to 40 %. Why a page of a chat that
/// still writes goes first is an open question. Far more pages here cost as well, on a made-up load
/// of long chats: 24 of them at once gave 112 tokens a second with 1,024 here, and 79 with 3,632
/// here and 18,076 of the others.
const WINDOW_KEPT: u32 = 1_536;

/// The same pages where a start has a host cache. The end of a chat comes back from there, so fewer
/// have to wait on the GPUs, and the long requests get the room. By count: a request that writes
/// takes up to 134 pages of the window's store, 70 of its own and the 64 before its prompt's end,
/// so 24 of them take 3,216, and with these the store has 3,288. More fit, for such an end is
/// copied as its answer begins: with 30 writing at once one play kept all text.
///
/// **One window, 64 pages, would lose no text** and leave 12 % more pages to the whole texts:
/// MEASURED on two MI210s, recorded coding sessions, 12 users with 24 chats, 24 and 32 users. It is
/// not taken (December 29, 2026). At 12 users with 24 chats the first token came 1.59 times as soon
/// and the whole answer 1.03 times, but a token, over the same tokens of each answer, came 0.92
/// times as fast, for more answers are written at one time; 0.93 was the least to be taken, written
/// before the plays.
const WINDOW_KEPT_BESIDE_HOST: u32 = 1_024;

/// The places of the window's store in the host's memory: a chat that rests takes up to two windows
/// of 64 pages, one before its end and one before the end of its last prompt, and each of the 32
/// request slots has room for its chat.
const TWO_WINDOWS: u32 = 2 * 64 * 32;

/// The steps of a request in a record: that of its last token, and of as many draft tokens behind
/// it as the rule judges.
pub(crate) const SIX: StepsKept = StepsKept {
    width: NonZeroU64::MIN.saturating_add(DRAFTS),
    fresh: None,
};

/// Its plans on two cards, its operators halved as the model's crate says: one of each size. Each
/// has room for a token from every row of a request.
///
/// # Errors
/// The builder's own word.
pub fn plans(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus_with_steps_kept(model, &Parallelism::of(&[2], &HALVES), catalog, at, SIX)
        .map_err(|e| format!("plan builder: {e:?}"))
}
