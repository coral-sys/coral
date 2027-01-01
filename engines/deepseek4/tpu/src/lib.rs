//! **DeepSeek-V4-Flash on a mesh of eight TPU v6e chips, cut over the chips by its model graph**
//! (plain Rust, no proof), the target [`tpu_deepseek4`]. The plan has a rank for each chip, all on
//! the one device, and a step of answers is to be one program, a step with prompts two. The startup
//! is coral-server-startup's, which every application shares, and the mesh is
//! coral-server-device-tpu's. This crate gives what is particular to the model there: how it is
//! read and cut, its stores, its step sizes and its settings.
//!
//! **It is not served**: [`STAND_INS`] says what it lacks. Its contracts are the mesh's own for
//! V4 ([`catalog`]) and its root is V4's (`engines/deepseek4/tpu-session`). Its programs are
//! built (`src/pins_v6e.rs`), and no run of them on chips has been judged. A test gives [`plans`] a
//! made-up digest for each program, and then speaks of the plans and not of any program.
#![forbid(unsafe_code)]

use coral_kernel_tpu::pools::v4;
use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_server_device_tpu::{card, MeshKind, PinsPrograms, NOT_MEASURED};
use coral_server_startup::policy::{Window, WindowPoolSizing};
use coral_server_startup::{
    token_settings, Application, BootConfig, Card, DecodeRule, OwnHostCache, Root, WorldConfig,
};

mod fed;
mod model;
mod pins_v6e;
mod plans;
mod policy;
mod session;

pub use fed::FedDeepSeek4;
pub use model::{whole_for_a_choice, LINES, MODEL, PARTS};
pub use plans::{catalog, plans, served_plans, shared_by, KIND, STEP_SIZES};

/// The tokens of the longest text, its prompt and its answer together: 320 pages.
pub const MAX_REQUEST_TOKENS: u64 = 40_960;

/// The tokens of a page, one number for all stores: one block of the layers whose entries stand
/// for 128 tokens, 32 of those of 4, and as many rows as the window sees.
pub const PAGE_ROWS: u64 = 128;

/// The requests that are served at once, each in one step.
pub const REQUESTS: u64 = 32;

/// The steps that are under way at one time.
const IN_FLIGHT: u32 = 1;

/// **The pages of a window store beside those that the running requests count on**, for chats that
/// wait: the next prompt of a chat finds what it said again as long as the window's rows of its end
/// are there. A running request takes them only when it lacks a page. What the requests count on
/// follows from the steps under way, the largest step and a page ([`Window::sized`]), as the start
/// counts it.
const fn window_kept(in_flight: u32) -> u32 {
    let load = WindowPoolSizing {
        request_slots: REQUESTS as u32,
        places: MAX_REQUEST_TOKENS as u32,
        ahead: in_flight,
        batches: in_flight,
        steps: 1_024,
        kept: 0,
    };
    let counted = Window::sized(PAGE_ROWS as u32, PAGE_ROWS as u32, load).pages;
    assert!(
        counted as u64 <= PAGES[1],
        "the store has not the pages of its requests"
    );
    PAGES[1] as u32 - counted
}

/// **The pages of the three stores, for all requests together**: of the entries; of the window's
/// rows with the raw rows of blocks of 128; and of the raw rows of blocks of 4. The last two give a
/// page back once the window has passed it. Each chip has every page whole. The contracts
/// say them (`coral_kernel_tpu::pools::v4`), since their programs are made for these numbers.
pub const PAGES: [u64; 3] = [
    v4::ENTRY_PAGES as u64,
    v4::WINDOW_PAGES as u64,
    v4::WINDOW_PAGES as u64,
];
const _: () = assert!(
    MAX_REQUEST_TOKENS.is_multiple_of(PAGE_ROWS) && PAGES[0] * PAGE_ROWS >= MAX_REQUEST_TOKENS
);

/// The programs that this target opens.
struct Programs;

impl PinsPrograms for Programs {
    const KIND: MeshKind = KIND;
    const KERNEL_MANIFESTS: [u8; 32] = pins_v6e::KERNEL_MANIFESTS;
}

/// What a plan names: the constants of the mesh, with as many lists in the tables of pages as the
/// target has requests.
fn constants() -> TargetConstants {
    let mesh = card::<Programs>();
    TargetConstants {
        max_requests: REQUESTS,
        ..(mesh.root.constants)()
    }
}

/// **How the model runs on the mesh**: one step in flight, no draft tokens, and no copy of a page
/// to the host's memory.
const CONFIG: BootConfig = BootConfig {
    world: WorldConfig {
        // The mesh is one device, and each chip has a rank of the plan.
        devices: 1,
        ranks: PARTS,
        max_pages: Some(PAGES[0]),
        page_rows: PAGE_ROWS,
        // Two are ruled for the served form (the word is fed on the chips). The first words come
        // with one.
        max_in_flight_batches: IN_FLIGHT,
        // The window's rows and the raw rows of open blocks lie in pages, so there is no state.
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
};

/// **DeepSeek-V4-Flash on the mesh**, the target `tpu-deepseek4`: up to [`REQUESTS`] requests at
/// once, a token of each a step. Not served. As the value is made it has to be one that a start
/// would take.
#[must_use]
pub const fn tpu_deepseek4() -> Application {
    let mesh = card::<Programs>();
    let target = Application {
        name: "tpu-deepseek4",
        card: Card {
            root: Root {
                constants,
                open: session::open_and_start,
                ..mesh.root
            },
            ..mesh
        },
        model: &MODEL,
        catalog,
        plans: |_, m, kernels, at, copies| served_plans(m, kernels, at)?.planned(copies),
        pictures: None,
        stand_ins: STAND_INS,
        config: CONFIG,
        policy: || Box::new(policy::ByArrivalFull),
        measured: NOT_MEASURED,
    };
    assert!(
        target.config.right_for(&target.card),
        "a target that no start takes"
    );
    target
}

/// **What stands between this target and being served.** A target with one of these is refused by
/// every build of `coral` but one for tests, and it is on no list that a command takes.
pub const STAND_INS: &[&str] = &[
    "unverified: what its contracts say of their programs was judged by nobody",
    "its answers: no run of it on v6e chips has been judged",
];

#[cfg(test)]
mod tests;
