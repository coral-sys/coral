//! Gemma 3 on the MI210 with the images of a request: the text of [`crate::MI210_GEMMA3`] on the
//! same two cards, and the picture part on both together, half the patches on each.
use crate::gemma3::{DRAFTS, MI210_GEMMA3, SIX};
use crate::kernels;
use crate::pictures_session;
use coral_kernel_mi210::catalog::catalog_picture;
use coral_model_gemma3::pictures::{
    Gemma3Pictures, WithPictures, HALVES_WITH_PICTURES, IMAGE_END, IMAGE_PADDING,
    IMAGE_PLACEHOLDER, IMAGE_START,
};
use coral_model_gemma3::vision::BY_PATCHES;
use coral_planner_lm::plan::halves::{
    plans_on_gpus_with_aux_inputs, AuxInputKernels, ByRows, Parallelism,
};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::TokenModel;
use coral_server_startup::{
    picture_form, AcceptancePrior, Application, BootConfig, Measured, WithDraftTokens,
    OwnHostCache, WorldConfig, PictureTokens,
};
use coral_server_startup::{Card, Root};
use coral_server_device_mi210::CARD;

/// **Gemma 3 with pictures on two MI210s.** What it does not say here is the text's. A record that
/// reads a picture has no draft tokens, for no plan of these takes any.
pub const MI210_GEMMA3_PICTURES: Application = Application {
    name: "mi210-gemma3-pictures",
    // A root of its own: behind the window, the pages before a prompt's end stay as young as the
    // last page of its answer. MEASURED on two MI210s on 28 December 2026, beside the card's common
    // root, in two rounds: with 32 chats later questions found 99.8 and 99.95 % of what could be
    // found again, where they had found 92.3 and 92.0 %, and with 24 chats 99.97 and 99.96, for
    // 98.4 and 98.8.
    card: Card {
        root: Root {
            open: pictures_session::open_and_start,
            ..CARD.root
        },
        ..CARD
    },
    model: &WithDraftTokens(Gemma3Pictures, DRAFTS),
    catalog: kernels::without_picture,
    plans: |source, m, kernels, at, copies| {
        plans_with_pictures(source, m, kernels, at)?.planned(copies)
    },
    pictures: Some(|rule| picture_form(rule, TOKENS, MOST_PICTURES)),
    config: BootConfig {
        world: WorldConfig {
            max_pages: Some(MAX_PAGES),
            window_kept_pages: Some(WINDOW_KEPT),
            host_cache_pages: OwnHostCache::NONE,
            prompt_ends_offloaded: false,
            ..MI210_GEMMA3.config.world
        },
        ..MI210_GEMMA3.config
    },
    // Startup does not ask for these measurements.
    // The attention of the picture part, a head of 72 numbers over all 4,096 patches: right kernels
    // were held against one unit and 5/1024 of the terms in all 27 layers on two drawn pictures, in
    // calculation. Each rounding at its worst takes 0.69 of that.
    //
    // The two of the text, each half of them, in every plan with text tokens: a token is given the
    // positions that it may see, its whole picture among them, so the layers with a sliding window
    // mask nothing. The same rule in all 62 layers, over two chats with one picture each, one
    // behind a long text and one in front of it. Right kernels took at most 0.71 of it in the
    // layers with a sliding window and 0.69 in the others, and 0.78 and 0.76 with the rounding of
    // each weight at its worst. A bound for the sums in 32 bits that takes every one of them as
    // rounded one way would add so much that they reach 1.16 and 0.90; done in 32 and in 64 bits
    // the sums differ by less than 0.01 of the rule. The picture part's were calculated for all
    // 4,096 patches; a card's half of its rows is measured with them, as each row stands by itself
    // there.
    policy: || Box::new(coral_gemma3_mi210_policy::GemmaPictures::default()),
    measured: Measured {
        draft_prior: Some(&DRAFT_PRIOR),
        ..MI210_GEMMA3.measured
    },
    ..MI210_GEMMA3
};

const _: () = assert!(MI210_GEMMA3_PICTURES
    .config
    .right_for(&MI210_GEMMA3_PICTURES.card));

/// As many batches in flight as the card says, by the number of the root that opens it.
const _: () = {
    let in_flight = coral_gemma3_mi210_session::SEVERAL_DEPTH as u32;
    assert!(matches!(&CARD.several, Some(s) if s.max_in_flight_batches == in_flight));
};

/// How often draft tokens from a request's own text were accepted: **counted on this server's own
/// answers to 1,688 questions on pictures** (28 December 2026, 1,128 of them in chats, 193,392
/// tokens, greedy), by a look-up in the prompt and the answer so far, without a GPU. A picture's
/// place matches nothing. The questions are those that the server was tuned with, and none of a
/// judged comparison. Behind 24 equal tokens and more stand 704 places, behind 16 to 23 447. They
/// count as 50 submitted draft tokens at each place, as Llama's target has it, and then a request's
/// own counts tell.
const DRAFT_PRIOR: AcceptancePrior = AcceptancePrior {
    drafter: &[],
    rates: [
        [0.17, 0.07, 0.04, 0.02, 0.01],
        [0.38, 0.21, 0.12, 0.06, 0.03],
        [0.52, 0.29, 0.14, 0.08, 0.05],
        [0.52, 0.28, 0.17, 0.12, 0.09],
        [0.61, 0.44, 0.33, 0.24, 0.18],
        [0.74, 0.56, 0.41, 0.31, 0.23],
        [0.75, 0.58, 0.46, 0.37, 0.30],
        [0.84, 0.71, 0.60, 0.53, 0.47],
        [0.96, 0.92, 0.89, 0.87, 0.84],
    ],
    submitted: 50.0,
};

// Without such numbers a server tries no draft token, and says nothing of it.
const _: () = assert!(MI210_GEMMA3_PICTURES.measured.draft_prior.is_some());

/// The most pages for each of the two GPUs of the store that keeps every step,
/// beside [`WINDOW_KEPT`]: **counted from the 27B's plans**, as the text target's own number. The
/// picture part's weights and the store of the kept pictures' rows take of a card as much as 677
/// pages, and the weights of q, k and v, and of o, which stand twice, as much as 3,125. A page a
/// GPU more does not fit, as a test holds.
const MAX_PAGES: u64 = 12_010;

/// The pages of the sliding-window store beside those of the 32 request slots: a split that was
/// chosen on the text's loads of long chats. The text's own server keeps more by now.
const WINDOW_KEPT: u32 = 1_024;

/// The most pictures of a chat.
const MOST_PICTURES: usize = 8;

/// The model's image tokens around a picture's places ([`IMAGE_START`]).
const TOKENS: PictureTokens = PictureTokens {
    start: IMAGE_START,
    place: IMAGE_PLACEHOLDER,
    end: IMAGE_END,
    padding: IMAGE_PADDING,
};

/// A record of the picture part makes one picture's rows.
const ONE_PICTURE: &[BatchBucketWire] = &[BatchBucketWire {
    requests: 1,
    tokens: 1,
}];

/// Its plans on two cards: the text's in halves, for records without a picture and for those with
/// one, and the picture part's, of which each card computes its half of the patches. How many
/// pictures' rows a card keeps is said once, in the row of the first operator's contract
/// (`embed_auxiliary`): the plans have it from there, and the server from the plans.
///
/// # Errors
/// The builder's own word.
pub fn plans_with_pictures(
    mut config: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let (makes, reads) = (catalog_picture(), kernels::with_picture());
    let classes = reads
        .classes_on(at.devices.len() as u64)
        .unwrap_or_default();
    // The nodes by their names: the same graph again, as the model was read.
    let vision = WithPictures::read(&mut config)
        .map_err(|e| format!("the picture part: {e:?}"))?
        .vision;
    let (first, cut) = (vision.before_the_patches(), vision.by_patches());
    let rows = Some(ByRows {
        lines: &BY_PATCHES,
        first: &first,
        cut: &cut,
    });
    let b = AuxInputKernels {
        makes: (&makes, ONE_PICTURE),
        rows,
        reads: (&reads, classes),
    };
    plans_on_gpus_with_aux_inputs(
        model,
        &Parallelism::of(&[2], &HALVES_WITH_PICTURES),
        catalog,
        at,
        SIX,
        &b,
    )
    .map_err(|e| format!("plan builder: {e:?}"))
}
