//! **Gemma 3 27B, text alone, on a mesh of eight TPU v6e chips, cut over the chips by its model
//! graph** (plain Rust, no proof). The plan has a rank for each chip, all on the one device, so
//! Coral checks how the model is cut; a step is to be one program. The startup is
//! coral-server-startup's, which every application shares, and the mesh is
//! coral-server-device-tpu's. This crate gives what is particular to the model there: its plans and
//! its settings. It is not served, and a build for tests starts it: [`STAND_INS`] says what it
//! lacks.
#![forbid(unsafe_code)]

use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_server_startup::{
    policy::{ShortPromptsFirst, UnreadTokens, Window, WindowPoolSizing},
    token_settings, Application, BootConfig, Card, DecodeRule, OwnHostCache, Root, WorldConfig,
};
use coral_server_device_tpu::{card, MeshKind, PinsPrograms, NOT_MEASURED};
use std::time::Duration;

mod fed;
pub mod pictures;
mod pins_pictures;
mod pins_v6e;
pub use pins_v6e::KERNEL_MANIFESTS;
mod plans;
pub use fed::FedGemma;
pub use pictures::{
    kernels_with_picture, kernels_without_picture, picture_merging, picture_plans,
    plans_with_pictures, tpu_gemma3_pictures, PICTURE_PAGES, STAND_INS as STAND_INS_WITH_PICTURES,
    STEPS_WITH_PICTURE,
};
pub use plans::{
    kernels_of, plans, plans_that_choose, served_plans, GREEDY_TWINS, KIND, PAGES, PAGE_ROWS,
    PARTS, REQUESTS, STEP_SIZES,
};

/// The programs that this target opens: 16, each step size's with all layers written out in one
/// text.
struct Programs;

impl PinsPrograms for Programs {
    const KIND: MeshKind = plans::KIND;
    const KERNEL_MANIFESTS: [u8; 32] = KERNEL_MANIFESTS;
}

/// The most steps under way at once. The programs can take a step's tokens from the picks of the
/// one before, on the chips, so that the next is on its way before the host has read the last. With
/// one under way the host gives them. It is one until a run on v6e chips had two beside a store
/// behind a window, which the mesh's card refuses before (`Card::several_beside_a_window`).
const IN_FLIGHT: u32 = 1;

/// The positions that a layer with a window sees.
const WINDOW: u32 = 1_024;

/// **What the target decides of each step**: short prompts are read first, and one that does not
/// fit is cut behind any token. No other line of the target says either. The first two numbers are
/// those of the mesh's Llama, which were chosen by a replay of recorded sessions; none was made for
/// this model. A step that reads beside writers may have as many rows as the largest step, so that
/// rule holds nothing back.
const POLICY: ShortPromptsFirst = ShortPromptsFirst {
    short: UnreadTokens(1_024),
    limit: Duration::from_millis(2_000),
    few_writers: 0,
    rows_beside: MOST_ROWS,
    greedy_twins: GREEDY_TWINS,
};

/// The most rows of a step.
const MOST_ROWS: u32 = {
    let (mut rows, mut n) = (0, 0);
    while n < STEP_SIZES.len() {
        if STEP_SIZES[n].tokens > rows {
            rows = STEP_SIZES[n].tokens;
        }
        n += 1;
    }
    rows as u32
};

/// The longest request: the model's own context.
const LONGEST: u32 = 131_072;

/// **The pages of the window's store beside those that the running requests count on**, for texts
/// that begin alike: what is left of the store's [`PAGES`], for which the programs are made. What
/// the requests count on follows from the steps under way, the largest step and a page
/// ([`Window::sized`]), as the start counts it.
const fn window_kept(in_flight: u32) -> u32 {
    let load = WindowPoolSizing {
        request_slots: REQUESTS as u32,
        places: LONGEST,
        ahead: in_flight,
        batches: in_flight,
        steps: MOST_ROWS,
        kept: 0,
    };
    let counted = Window::sized(WINDOW, PAGE_ROWS as u32, load).pages;
    assert!(
        counted as u64 <= PAGES[1],
        "the store has not the pages of its requests"
    );
    PAGES[1] as u32 - counted
}

/// What a plan of the target names: the constants of the mesh, with as many lists in the tables of
/// pages as the target has requests.
fn constants() -> TargetConstants {
    let mesh = card::<Programs>();
    TargetConstants {
        max_requests: REQUESTS,
        ..(mesh.root.constants)()
    }
}

/// **Gemma 3 27B, text alone, on the mesh**, the target `tpu-gemma3`. Up to 64 requests at once, a
/// token of each a step, one step in flight, and no draft tokens. Not served.
///
/// The programs are made for the pages of both stores. So a start with `--max-in-flight 2`, once
/// the card takes it, names the pages that two steps under way leave (`window_kept(2)`) by
/// `--window-kept-pages`.
///
/// As the value is made it has to be one that a start would take.
pub const fn tpu_gemma3() -> Application {
    let mesh = card::<Programs>();
    let target = Application {
        name: "tpu-gemma3",
        card: Card {
            root: Root {
                constants,
                ..mesh.root
            },
            ..mesh
        },
        model: &FedGemma,
        catalog: plans::kernels,
        plans: |source, m, kernels, at, copies| {
            served_plans(source, m, kernels, at)?.planned(copies)
        },
        pictures: None,
        stand_ins: STAND_INS,
        config: BootConfig {
            world: WorldConfig {
                // The mesh is one device, and each chip has a rank of the plan.
                devices: 1,
                ranks: PARTS,
                max_pages: Some(PAGES[0]),
                page_rows: PAGE_ROWS,
                max_in_flight_batches: IN_FLIGHT,
                recurrent_states: None,
                window_kept_pages: Some(window_kept(IN_FLIGHT)),
                // The mesh's backend refuses a copy of a page to the host's memory.
                host_cache_pages: OwnHostCache::NONE,
                prompt_ends_offloaded: false,
                tokens_per_host_state: None,
            },
            rules: &[DecodeRule {
                id: SAMPLE_ONE,
                vocab: vocab_of,
                settings: token_settings,
            }],
            // No step of this model was timed here: the limit of the mesh's other targets.
            step_limit_secs: 60,
        },
        policy: || Box::new(POLICY),
        measured: NOT_MEASURED,
    };
    assert!(
        target.config.right_for(&target.card),
        "a target that no start takes"
    );
    target
}

/// **What stands between this target and being served.** A target with one of these is refused by
/// every build of `coral` but one for tests, and the command of a served build does not know its
/// name.
pub const STAND_INS: &[&str] = &[
    "its answers: no word of it has been judged",
    "its programs on chips: no whole step of them and no server with them ran on v6e chips",
    "that every value which a request still lists before its window is a number: neither checked nor proved",
];

#[cfg(test)]
mod tests;
