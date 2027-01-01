//! **Gemma 3 27B with the pictures of a request, on the same mesh** (plain Rust, no proof): the
//! target [`tpu_gemma3_pictures`]. What it does not say here is the text's
//! ([`crate::tpu_gemma3`]).
//!
//! A batch of its own computes a picture's 256 rows, by the encoder's program, and leaves them in
//! the store of kept pictures. The next step that reads them has all of them at once, and stores
//! their keys and values into the pages, where every later step finds them.
use crate::plans::KIND;
use crate::{pins_pictures, window_kept, REQUESTS};
use coral_model_gemma3::pictures::{
    Gemma3Pictures, IMAGE_END, IMAGE_PADDING, IMAGE_PLACEHOLDER, IMAGE_START,
};
use coral_plan_schema::open::TargetConstants;
use coral_server_device_tpu::{card, MeshKind, PinsPrograms};
use coral_server_startup::{
    picture_form, Application, BootConfig, Card, PictureTokens, Root, WorldConfig,
};

mod plans;
pub use plans::{
    kernels_with_picture, kernels_without_picture, picture_merging, picture_plans,
    picture_plans_that_choose, plans_with_pictures, ONE_PICTURE, PICTURE_PAGES, STEPS_WITH_PICTURE,
};

/// The programs that this target opens: the encoder's, those of the steps without a picture, and
/// those of the steps with one.
struct Programs;

impl PinsPrograms for Programs {
    const KIND: MeshKind = KIND;
    const KERNEL_MANIFESTS: [u8; 32] = pins_pictures::KERNEL_MANIFESTS;
}

/// The steps under way at once: one. The builder of plans with pictures refuses a model whose steps
/// take their tokens on the chips, so the host reads each token before it sends the next step.
const IN_FLIGHT: u32 = 1;

/// The most pictures of a chat.
const MOST_PICTURES: usize = 8;

/// The model's image tokens around a picture's places ([`IMAGE_START`]).
const TOKENS: PictureTokens = PictureTokens {
    start: IMAGE_START,
    place: IMAGE_PLACEHOLDER,
    end: IMAGE_END,
    padding: IMAGE_PADDING,
};

/// The mesh's constants, with as many lists in the tables of pages as the target has requests.
fn constants() -> TargetConstants {
    let mesh = card::<Programs>();
    TargetConstants {
        max_requests: REQUESTS,
        ..(mesh.root.constants)()
    }
}

/// **Gemma 3 27B with pictures, on the mesh**, the target `tpu-gemma3-pictures`. Not served.
///
/// As the value is made it has to be one that a start would take.
pub const fn tpu_gemma3_pictures() -> Application {
    let (mesh, text) = (card::<Programs>(), crate::tpu_gemma3());
    let target = Application {
        name: "tpu-gemma3-pictures",
        card: Card {
            root: Root {
                constants,
                ..mesh.root
            },
            ..mesh
        },
        model: &Gemma3Pictures,
        catalog: kernels_without_picture,
        plans: |source, m, kernels, at, copies| {
            plans_with_pictures(source, m, kernels, at)?.planned(copies)
        },
        pictures: Some(|rule| picture_form(rule, TOKENS, MOST_PICTURES)),
        stand_ins: STAND_INS,
        config: BootConfig {
            world: WorldConfig {
                max_pages: Some(PICTURE_PAGES[0]),
                max_in_flight_batches: IN_FLIGHT,
                window_kept_pages: Some(window_kept(IN_FLIGHT)),
                ..text.config.world
            },
            ..text.config
        },
        ..text
    };
    assert!(
        target.config.right_for(&target.card),
        "a target that no start takes"
    );
    target
}

/// **What stands between this target and being served.** Every build of `coral` but one for tests
/// refuses a target with one of these.
pub const STAND_INS: &[&str] = &[
    "its answers: no word of it has been judged",
    "its programs on chips: nine of the 27 ran on none, and no server with all of them ran",
    "the attention for a picture's rows and that over the whole text's store: what is believed of their ten texts is not in force, of six not even written down",
    "that every value which a request still lists before its window is a number: neither checked nor proved",
];
