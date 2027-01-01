//! **The model as an application of Coral's shared start** (`coral-server-startup`), with the
//! planner of its own: a made-up card, whose kernels are those of the simulated CPU. The start
//! names no planner, so it takes this one as it takes that of the language models. No device is
//! opened here: `tests/corals_scheduler.rs` has Coral's batch scheduler over the model's session.
use coral_model_diffusion::graph::{ops::BLOCK_REFINE, BlockConfig, BlockDiffusion};
use coral_plan_schema::config::{ConfigReader, ModelError, ModelSpec};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::planned::{CopyPages, Placement, PlannedDeployment};
use coral_plan_schema::token_step::{MadeTable, PromptForm, TokenFamily, TokenModel};
use coral_planner_block_diffusion::plan::{build, BlockTarget};
use coral_server_startup::{
    free_host_memory, policy::ByArrival, Application, BootConfig, ClientSettings, Card,
    CardKernels, CopyPacing, DecodeRule, Files, Listed, Measured, NoSession, OwnHostCache,
    RefusedRequest, Root, RuleSettings, WorldConfig,
};
use coral_test_plans::block::{target, REQUESTS};
use std::time::Duration;

/// The model, as the start reads it.
struct Family;

impl ModelSpec for Family {
    fn name(&self) -> &'static str {
        BlockDiffusion.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        BlockDiffusion.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        BlockDiffusion.reference(config)
    }
}

impl TokenFamily for Family {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        Ok(TokenModel {
            // Its planner reads the graph of the reference model, and the start reads none.
            graph: ModelGraph::default(),
            reference: self.reference(&mut source.clone())?,
            stores: vec![],
            regions: vec![],
            region_of: vec![],
            max_context_tokens: BlockConfig::read(&mut source.clone())?.context,
            prompt: PromptForm::Pieces,
        })
    }

    fn tables(&self, _: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Ok(vec![])
    }
}

/// The model's plans, by the planner of block diffusion.
fn plans(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
    copies: &CopyPages,
) -> Result<PlannedDeployment, String> {
    if *copies != CopyPages::default() {
        return Err("a request of this model has no pages to copy".into());
    }
    let on = BlockTarget {
        device_kind: at.device_kind.clone(),
        backend: at.backend.clone(),
        copy_digest: at.copy_digest.clone(),
        host_copy_digest: at.host_copy_digest.clone(),
        host_read_digest: at.host_read_digest.clone(),
        requests: at.slots,
    };
    build(
        model.reference.clone(),
        catalog,
        &on,
        model.max_context_tokens,
    )
    .map(|made| made.planned())
    .map_err(|e| format!("plan builder: {e:?}"))
}

fn digest(of: Vec<u8>) -> [u8; 32] {
    of.try_into().expect("a digest of 32 bytes")
}

/// Where the rule's words say how many places an answer has, and the size of the vocabulary
/// (`BlockModel::rule_words`).
const PLACES_WORD: usize = 3;
const VOCAB_WORD: usize = 4;

/// **What the rule makes of a request that comes over HTTP**: it reads no parameter, and an answer
/// has as many tokens as the model says. So a shorter answer, a choice of tokens by chance and a
/// token that ends an answer are refused by name, and never left out without a word. A client that
/// asks for no less than a whole answer, or for the surest tokens, gets what it asks for.
///
/// # Errors
/// The name of the key that asks for what this rule cannot do.
pub fn settings(words: &[u64], asked: ClientSettings<'_>) -> Result<RuleSettings, RefusedRequest> {
    let places = words
        .get(PLACES_WORD)
        .and_then(|n| u32::try_from(*n).ok())
        .unwrap_or(0);
    let surest = asked.temperature.is_some() && asked.sampling.temperature_bits == 0;
    let refused = [
        ("max_tokens", asked.max_tokens.is_some_and(|n| n < places)),
        ("temperature", asked.temperature.is_some() && !surest),
        ("top_p", asked.top_p.is_some() && !surest),
        ("top_k", asked.top_k.is_some() && !surest),
        ("min_p", asked.min_p.is_some() && !surest),
        ("seed", asked.seed.is_some() && !surest),
        ("stop_token_ids", !asked.stop_token_ids.is_empty()),
    ];
    match refused.iter().find(|(_, cannot)| *cannot) {
        Some((key, _)) => Err(RefusedRequest::Key((*key).into())),
        None => Ok(RuleSettings {
            params: vec![],
            max_new: places,
            stop: vec![],
        }),
    }
}

/// The application.
pub const BLOCK_DIFFUSION: Application = Application {
    name: "example-block",
    card: Card {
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
        groups: &[],
        several: None,
        host_copies_seen: false,
        several_beside_a_window: false,
        several_beside_states: false,
        load_holds: None,
        chips: None,
        root: Root {
            constants: || {
                let t = target();
                TargetConstants {
                    device_kind: t.device_kind,
                    backend: t.backend,
                    first_gpu: 1,
                    max_requests: REQUESTS,
                    device_memory_bytes: 1 << 31,
                    max_plan_device_bytes: 1 << 30,
                    copy_digest: t.copy_digest,
                    host_copy_digest: digest(t.host_copy_digest),
                    host_slice_digest: [0; 32],
                    host_read_digest: digest(t.host_read_digest),
                }
            },
            runtime: || [0; 32],
            sha256: coral_runtime_serving::sha256,
            file_digest: coral_runtime_serving::file_digest,
            built_for_avx2: coral_runtime_serving::built_for_avx2,
            operator_descriptions: &[],
            look_first: |_| Ok(()),
            open: |_, _, _, _| Err(NoSession::Stopped),
            untested_driver: None,
        },
    },
    model: &Family,
    catalog: coral_cpu_kernels::catalog,
    plans,
    pictures: None,
    stand_ins: &["nothing here opens a device: the card is made up"],
    config: BootConfig {
        world: WorldConfig {
            devices: 1,
            ranks: 1,
            max_pages: Some(1),
            page_rows: 1,
            max_in_flight_batches: 1,
            recurrent_states: None,
            window_kept_pages: None,
            host_cache_pages: OwnHostCache::NONE,
            prompt_ends_offloaded: false,
            tokens_per_host_state: None,
        },
        rules: &[DecodeRule {
            id: BLOCK_REFINE,
            vocab: |words| u32::try_from(*words.get(VOCAB_WORD)?).ok(),
            settings,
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

const _: () = assert!(BLOCK_DIFFUSION.config.right_for(&BLOCK_DIFFUSION.card));
