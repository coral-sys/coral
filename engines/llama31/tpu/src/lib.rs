//! **Llama 3.1 on a mesh of eight TPU chips, cut over the chips by its model graph** (plain Rust,
//! no proof): the target [`tpu`], on v5e chips, and beside it [`tpu_v6e`], on v6e chips.
//! The plan has a rank for each chip, all on the one device, so Coral checks how the model is
//! cut; neighbouring units are merged into one program each. The startup is coral-server-startup's,
//! which every application shares, and the mesh is coral-server-device-tpu's. This crate gives what
//! is particular to the model there: its plans, and for each target its settings, its sizes, the
//! pin of its programs, and what it lacks to be served ([`Form`]).
#![forbid(unsafe_code)]

use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_server_startup::{
    token_settings, Application, BootConfig, Card, DecodeRule, OwnHostCache, Root, WorldConfig,
};
use coral_server_device_tpu::{card, NOT_MEASURED};

mod fed;
mod forms;
mod pins;
mod pins_v6e;
mod plans;
pub use forms::{Form, Tpu, TpuV6e};
pub use coral_server_device_tpu::PinsPrograms;
pub use plans::{merged_plans, plans, served_plans, with_twins, without, ProgramOf, PARTS};

const RULES: &[DecodeRule] = &[DecodeRule {
    id: SAMPLE_ONE,
    vocab: vocab_of,
    settings: token_settings,
}];

/// What a plan of the target `F` names: the constants of the mesh, with as many lists in the block
/// table as the target has requests.
fn constants<F: Form>() -> TargetConstants {
    let mesh = card::<F>();
    TargetConstants {
        max_requests: F::REQUESTS,
        ..(mesh.root.constants)()
    }
}

/// **Llama 3.1 on the mesh**, the target `tpu`. Up to 32 requests at once, a token of each a step,
/// one step in flight, and no draft tokens.
///
/// How long a request may be follows from the kernels: their block table has 64 entries for each
/// request, of 128 positions each, so prompt and answer together are 8,192 tokens at the most, and
/// the server refuses a longer request.
#[must_use]
pub const fn tpu() -> Application {
    on_the_mesh::<Tpu>()
}

/// **Llama 3.1 on eight v6e chips**, the target `tpu-v6e`. Up to 256 requests at once, a token of
/// each a step, and two steps in flight: the second takes its tokens on the chips, from the picks
/// of the first. A request has at most 131,072 tokens, the model's own context: 512 pages of 256.
#[must_use]
pub const fn tpu_v6e() -> Application {
    on_the_mesh::<TpuV6e>()
}

/// The target `F`. As the value is made it has to be one that a start takes.
const fn on_the_mesh<F: Form>() -> Application {
    let mesh = card::<F>();
    let target = Application {
        name: F::NAME,
        card: Card {
            root: Root {
                constants: constants::<F>,
                ..mesh.root
            },
            ..mesh
        },
        model: F::MODEL,
        catalog: F::catalog,
        plans: |source, m, kernels, at, copies| {
            served_plans::<F>(source, m, kernels, at)?.planned(copies)
        },
        pictures: None,
        stand_ins: F::STAND_INS,
        config: BootConfig {
            world: WorldConfig {
                // The mesh is one device, and each chip has a rank of the plan.
                devices: 1,
                ranks: PARTS,
                max_pages: Some(F::PAGES),
                page_rows: F::PAGE_ROWS,
                // The mesh's backend tells ends in the order of its log, uploads among them, so a
                // staging slot comes back only once every launch before that upload has ended. The
                // session keeps slots for as many steps as may be under way.
                max_in_flight_batches: F::IN_FLIGHT,
                recurrent_states: None,
                window_kept_pages: None,
                // The mesh's backend refuses a copy of a page to the host's memory.
                host_cache_pages: OwnHostCache::NONE,
                prompt_ends_offloaded: false,
                tokens_per_host_state: None,
            },
            rules: RULES,
            // Not measured here. A step of 512 rows takes some 15 ms in upstream's own code.
            step_limit_secs: 60,
        },
        policy: F::policy,
        measured: NOT_MEASURED,
    };
    assert!(
        target.config.right_for(&target.card),
        "a target that no start takes"
    );
    target
}

#[cfg(test)]
mod tests;
