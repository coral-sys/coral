//! A third party's server program: a card of its own that serves Llama 3.1 through Coral's shared
//! boot. Its GPUs, kernels and verified startup are made up, so it serves nothing; that it builds
//! shows that such a root needs no line of Coral's own.
#![forbid(unsafe_code)]

use coral_model_llama31::Llama31;
use coral_planner_lm::plan::on_one_gpu;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_server_startup::{
    policy::ByArrival, free_host_memory, BootConfig, Application, Card, CopyPacing, token_settings,
    DecodeRule, Files, CardKernels, Listed, Measured, NoSession, Root, TargetGroup, OwnHostCache,
    WorldConfig,
};
use std::time::Duration;

/// The card, as the shared boot takes it.
const CARD: Card = Card {
    device_noun: "Example",
    most_ranks: 1,
    gpus: || Ok(Listed { own: 1, all: 1 }),
    host_memory: free_host_memory,
    nodes_memory: || None,
    card_memory: || None,
    kernels: CardKernels {
        manifests: Files::Folder("manifests"),
        digests: &[],
        object_suffix: ".o",
    },
    groups: &[TargetGroup {
        name: "runtime",
        files: Files::Listed {
            list: "runtime-files",
            root: "--runtime",
        },
    }],
    several: None,
    host_copies_seen: false,
    several_beside_a_window: false,
    several_beside_states: false,
    load_holds: None,
    chips: None,
    root: Root {
        constants: || TargetConstants {
            device_kind: "example:1".to_string(),
            backend: "example".to_string(),
            first_gpu: 1,
            max_requests: 1,
            device_memory_bytes: 1 << 31,
            max_plan_device_bytes: 1 << 30,
            copy_digest: vec![0; 32],
            host_copy_digest: [0; 32],
            host_slice_digest: [0; 32],
            host_read_digest: [0; 32],
        },
        runtime: || [0; 32],
        sha256: |_| [0; 32],
        file_digest: |_| [0; 32],
        built_for_avx2: || false,
        // Its library says nothing of any operator. That hides none: the start names each one that
        // is not the model's, by verified startup's report.
        operator_descriptions: &[],
        look_first: |_| Ok(()),
        open: |_, _, _, _| Err(NoSession::Stopped),
        untested_driver: None,
    },
};

/// Llama 3.1 on the card.
const EXAMPLE: Application = Application {
    name: "example",
    card: CARD,
    model: &Llama31,
    catalog: KernelCatalogWire::default,
    plans: |source, m, kernels, at, copies| on_one_gpu(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: &["nothing here opens a device: the card is made up"],
    config: BootConfig {
        world: WorldConfig {
            devices: 1,
            ranks: 1,
            max_pages: Some(64),
            page_rows: 16,
            max_in_flight_batches: 1,
            recurrent_states: None,
            window_kept_pages: None,
            host_cache_pages: OwnHostCache::NONE,
            prompt_ends_offloaded: false,
            tokens_per_host_state: None,
        },
        rules: &[DecodeRule {
            id: SAMPLE_ONE,
            vocab: vocab_of,
            settings: token_settings,
        }],
        step_limit_secs: 60,
    },
    policy: || Box::new(ByArrival),
    measured: Measured {
        initial_copy_pacing: CopyPacing {
            pages: 1,
            page_time: Duration::from_millis(1),
        },
        draft_prior: None,
        side_by_side_tokens: 0,
    },
};

const _: () = assert!(EXAMPLE.config.right_for(&EXAMPLE.card));

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = coral_server_command::run(&args, &[&EXAMPLE], &mut std::io::stdout());
    let code = code.unwrap_or_else(|e| {
        eprintln!("example: cannot write to standard output: {e}");
        coral_server_command::REFUSED
    });
    // No library of a vendor is loaded, so no exit code of one can wait for a GPU.
    coral_server_command::end(code, |code| std::process::exit(code))
}
