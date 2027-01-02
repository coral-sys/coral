//! **DeepSeek-V4 on four H100s: an experiment, and no server.** Its numbers, as a target gives them
//! to the shared boot: the model's form, the pages, the classes of records and the settings of a
//! session. And the target itself ([`experiment`]), which only a start for tests takes, whose
//! kernels are the stand-ins of [`coral_test_plans::v4_slice`]: no code is behind them. Such a
//! start ends at the first thing that V4 lacks, and says it.
//!
//! The number of pages is counted from the sizes of the pages and of the weights, not measured.
//! What a plan needs for its own values is not counted.
#[path = "../support/planner_of.rs"]
#[allow(dead_code, reason = "only the planner of the experiment is asked here")]
pub mod planner_of;

use planner_of::v4_on_one_or_four;
use coral_cpu_kernels::codes;
use coral_deepseek4_h100_session as root;
use coral_kernel_h100::catalog::by_vocab::NamedEntries;
use coral_kernel_h100::catalog::by_vocab::vocab_129280::{
    by_contract, of_the_cut_model, without_an_index, ONE_PRODUCT,
};
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_deepseek4_h100::LINES;
use coral_model_deepseek4::{DeepSeek4Config, DeepSeek4Model, WindowReads};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_kernel_h100::places::NoEntry;
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{
    ops::SAMPLE_ONE, vocab_of, MadeTable, PromptForm, StoreWire, TokenFamily, TokenModel,
};
use coral_server_startup::{
    policy::ByArrival, BootConfig, Application, Card, CardKernels, token_settings, DecodeRule,
    Files, Listed, Measured, TargetGroup, OwnHostCache, WorldConfig,
};
use coral_server_device_h100::{CARD, CUBLASLT, CUDA_RUNTIME, NCCL_OF_FOUR};
use coral_deepseek4_h100::{BLOCK, H100_DEEPSEEK4};
use coral_test_plans::v4_slice::{cut, one_card, SliceForm, stand_ins, CLASSES, PAGE_ROWS, SLICE};

/// The words of the longest text, its prompt and its answer together, where the checkpoint allows
/// 1,048,576: as many as the contracts of its kept rows take, and the rows of its tables of angles.
pub const LONGEST: u64 = match SLICE.longest {
    Some(words) => words,
    None => panic!("the target says its longest text"),
};
/// The GPUs. A single GPU is for the first plans of the tiny model alone: the published one does
/// not fit on it.
pub const GPUS: usize = 4;
/// The requests that run at once.
pub const REQUEST_SLOTS: u64 = 32;
/// The pages of the store that keeps every step's entries: twelve texts of 524,288 words. The 32
/// longest sessions of the tuning load of 32 at once take 41,228 together, counted from their
/// lengths. Not every request slot can hold a text of full length at once: such requests wait.
pub const PAGES: u64 = 12 * 4_096;

/// How many of the last steps the stores behind the window keep.
const BACK: u32 = 128;
/// The stores of pages, each on pages of a whole block of the layers whose entries stand for 128
/// words: number 0 keeps every step's entries, those of 4 words, of 128 and of the index; 1 has the
/// rows of the window and the raw rows that an entry of 128 words is made of; 2 the raw rows for
/// the entries of 4 words and of the index. A step reads 8 steps of the last one back. It is said
/// to keep 128 all the same, since a record names one number of pages that left for all such
/// stores, and a startup refuses two that say another number. On pages of 128 rows it costs
/// nothing: a request has as many pages for 8 steps as for 128.
pub const STORES: [StoreWire; 3] = [
    keeps(None),
    keeps(Some(BACK as u64)),
    keeps(Some(BACK as u64)),
];

const fn keeps(back: Option<u64>) -> StoreWire {
    StoreWire {
        cells: None,
        steps_read: back,
        in_place: false,
    }
}

/// How it runs. The start multiplies `max_pages` by the GPUs, since each of several GPUs holds its
/// part of a page elsewhere. Here every GPU holds each page whole, so the number is a quarter of
/// [`PAGES`].
pub const CONFIG: BootConfig = BootConfig {
    world: on(GPUS),
    rules: &[DecodeRule {
        id: SAMPLE_ONE,
        vocab: vocab_of,
        settings: token_settings,
    }],
    // No step of this model was timed: the limit of Llama's target.
    step_limit_secs: 60,
};

const fn on(gpus: usize) -> WorldConfig {
    WorldConfig {
        gpus,
        max_pages: Some(PAGES / gpus as u64),
        page_rows: PAGE_ROWS,
        max_in_flight_batches: 1,
        recurrent_states: None,
        // Requests share prefixes, but the stores behind the window have no pages beside those of
        // the request slots for them: nobody has measured how many that takes. `--prefix-cache off`
        // turns the sharing off.
        window_kept_pages: Some(0),
        host_cache_pages: OwnHostCache::NONE,
        prompt_ends_offloaded: false,
        tokens_per_host_state: None,
    }
}
const _: () = assert!(CONFIG.right_for(&Card {
    several: Some(NCCL_OF_FOUR),
    ..CARD
}));

/// What keeps the experiment from ever being served, a row each.
pub const STAND_INS: &[&str] = &[
    "an experiment: none of its plans was compared",
    "stand-ins for kernels: no code is behind them",
    "the law that judges how four GPUs share its operators (coral/partition-deepseek4) is written and not proved",
];

/// **The target of the experiment.** Its card is the H100's, but that four GPUs are there whatever
/// the host has, that the kernel table is that of the stand-ins, whose files nobody has, and that
/// it opens by V4's own root.
pub fn experiment() -> Application {
    let table = codes().map(|c| (&*format!("stand-in {}", c.name).leak(), c.sha256));
    Application {
        name: "h100-deepseek4-experiment",
        card: Card {
            gpus: || {
                Ok(Listed {
                    own: GPUS,
                    all: GPUS,
                })
            },
            kernels: CardKernels {
                manifests: Files::CommittedList(root::kernels()),
                digests: Vec::leak(table.collect()),
                object_suffix: ".cubin",
            },
            groups: Vec::leak(vec![
                TargetGroup {
                    name: "pick manifests",
                    files: Files::CommittedList(root::picks()),
                },
                TargetGroup {
                    name: "struct tables",
                    files: Files::CommittedList(root::structs()),
                },
                CUDA_RUNTIME,
                CUBLASLT,
            ]),
            several: Some(NCCL_OF_FOUR),
            root: H100_DEEPSEEK4.card.root,
            ..CARD
        },
        model: &WHOLE_BY_TOKEN,
        catalog,
        plans: |source, m, kernels, at, copies| {
            plans_in_floats(source, m, kernels, at)?.planned(copies)
        },
        pictures: None,
        stand_ins: STAND_INS,
        outside_plugins: &[],
        config: CONFIG,
        policy: || Box::new(ByArrival),
        measured: Measured {
            initial_copy_pacing: H100_DEEPSEEK4.measured.initial_copy_pacing,
            draft_prior: None,
            side_by_side_tokens: 0,
        },
    }
}

/// This model, but that a prompt goes in one token a record. A piece of a prompt ends where a page
/// does, and the widest class here takes 32 steps, fewer than a page has: a start with pieces would
/// be refused once the weights are loaded. So a prompt goes in word by word until a class of 32
/// requests and 128 steps or more is there.
struct ByToken(&'static dyn TokenFamily);

static WHOLE_BY_TOKEN: ByToken = ByToken(&SLICE);
static SHORT_BY_TOKEN: ByToken = ByToken(&SHORT);
static LONG_BY_TOKEN: ByToken = ByToken(&LONG);

impl ModelSpec for ByToken {
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn model_types(&self) -> &'static [&'static str] {
        self.0.model_types()
    }
    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        self.0.reference(config)
    }
}

impl TokenFamily for ByToken {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        Ok(TokenModel {
            prompt: PromptForm::OneToken,
            ..self.0.read(source)?
        })
    }
    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.0.tables(source)
    }
}

/// **One GPU's part of four as a small model of its own: never served, and its words mean
/// nothing.** Three layers, one of each kind, with a quarter of the heads and of the groups of
/// attention's result ([`one_of_four_config`]), a shared expert of 512 numbers, and the weights of
/// the first 64 of 256 experts: what the other GPUs would add is missing. Its rows are read as far
/// back as they are needed: the server's three stores of pages, one that keeps all, one of the last
/// 128 and one of which 8 are read. So the contracts for one GPU of four can be asked on one card.
pub struct OneOfFour {
    /// The words of its longest text. Up to 2,051 of them attention reads every entry; from 2,052
    /// on an index chooses.
    texts: u64,
}

/// The part whose texts are too short for the index.
pub static SHORT: OneOfFour = OneOfFour { texts: 2_048 };
/// The part with the index, whose texts are as long as the server's: its scores are as wide as
/// there.
pub static LONG: OneOfFour = OneOfFour { texts: LONGEST };

impl OneOfFour {
    fn model(&self, config: &mut ConfigReader) -> Result<DeepSeek4Model, ModelError> {
        let c = DeepSeek4Config::read(config)?;
        let c = DeepSeek4Config {
            max_context_tokens: LONGEST,
            max_request_tokens: self.texts,
            shared_expert_dim: 512,
            loaded_experts: 64,
            reads: WindowReads::LastSteps,
            ..c
        };
        DeepSeek4Model::new(c).map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
    }
}

impl ModelSpec for OneOfFour {
    fn name(&self) -> &'static str {
        "one GPU's part of DeepSeek-V4"
    }
    fn model_types(&self) -> &'static [&'static str] {
        SLICE.model_types()
    }
    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        self.model(config)?
            .reference()
            .map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
    }
}

impl TokenFamily for OneOfFour {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        // Every key is read.
        reference_of(self, &mut source.clone())?;
        // Its stores are the server's: what is read 8 steps back has one of its own, since a store
        // has one word for how far back a step reads it.
        let m = self.model(&mut source)?.token_model();
        m.map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
    }
    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        SLICE.tables(source)
    }
}

/// Its `config.json`: the published one with the slice's three layers, 16 heads and 2 groups.
///
/// # Errors
/// The published file does not say these things as this reads them.
pub fn one_of_four_config() -> Result<String, String> {
    let quarter = [
        ("\"num_attention_heads\": 64", "\"num_attention_heads\": 16"),
        ("\"o_groups\": 8", "\"o_groups\": 2"),
    ];
    quarter
        .iter()
        .try_fold(
            cut(SliceForm::AsStored)?,
            |text, (whole, part)| match text.matches(whole).count() {
                1 => Ok(text.replace(whole, part)),
                n => Err(format!("{whole} stands {n} times in the published file")),
            },
        )
}

/// One GPU, and no group of several.
const ALONE: WorldConfig = on(1);

/// [`experiment`] on one GPU.
pub fn experiment_on_one() -> Application {
    Application {
        config: BootConfig {
            world: ALONE,
            ..CONFIG
        },
        ..experiment()
    }
}

/// **The target of [`SHORT`]** on one GPU, over V4's own contracts: it starts for tests alone, and
/// no further than the first step that no contract takes.
pub fn one_of_four() -> Application {
    let whole = experiment();
    Application {
        name: "h100-deepseek4-one-of-four-experiment",
        // It serves on one GPU: no file of the collective library is asked, nor given by a fake
        // start.
        card: Card {
            several: None,
            kernels: CardKernels {
                digests: LAUNCH_DIGESTS,
                ..whole.card.kernels
            },
            ..whole.card
        },
        model: &SHORT_BY_TOKEN,
        catalog: contracts_without_an_index,
        plans: |source, m, kernels, at, copies| {
            v4_on_one_or_four(source, m, kernels, at)?.planned(copies)
        },
        config: BootConfig {
            world: ALONE,
            ..CONFIG
        },
        ..whole
    }
}

/// **The same with the index in its graph**, the target of [`LONG`]. The contract of the index's
/// choice is for a store of exactly [`PAGES`] pages, as this has where no option says another
/// number.
pub fn one_of_four_long() -> Application {
    Application {
        name: "h100-deepseek4-one-of-four-long-experiment",
        model: &LONG_BY_TOKEN,
        catalog: v4_contracts,
        ..one_of_four()
    }
}

/// The contracts of V4 for one GPU of four, the one list that the slice's plans ask too. A contract
/// whose text has a fault has no entry: the start then ends at its step, and [`faults`] says why.
fn v4_contracts() -> KernelCatalogWire {
    listed(by_contract(&CLASSES, BLOCK))
}

/// The same for a model whose layers have no index.
fn contracts_without_an_index() -> KernelCatalogWire {
    let mut all = by_contract(&CLASSES, BLOCK);
    all.retain(|(name, _)| !ONE_PRODUCT.contains(name));
    all.extend(without_an_index(&CLASSES));
    listed(all)
}

fn listed(contracts: NamedEntries) -> KernelCatalogWire {
    let entries = contracts
        .into_iter()
        .chain(of_the_cut_model(&CLASSES))
        .flat_map(|(_, entries)| entries.unwrap_or_default())
        .collect();
    KernelCatalogWire {
        entries,
        weight_relayouts: vec![],
        images: vec![],
        batch_buckets: vec![BatchBucketListWire {
            devices: 1,
            buckets: CLASSES.to_vec(),
        }],
    }
}

/// The contracts of the list whose text has a fault, each with it.
pub fn faults() -> Vec<(&'static str, NoEntry)> {
    by_contract(&CLASSES, BLOCK)
        .into_iter()
        .chain(of_the_cut_model(&CLASSES))
        .chain(without_an_index(&CLASSES))
        .filter_map(|(name, entries)| entries.err().map(|why| (name, why)))
        .collect()
}

/// The stand-ins, for plans on one GPU and on all.
fn catalog() -> KernelCatalogWire {
    let classes = [1, GPUS as u64].map(|devices| BatchBucketListWire {
        devices,
        buckets: CLASSES.to_vec(),
    });
    KernelCatalogWire {
        batch_buckets: classes.into(),
        ..stand_ins(&one_card())
    }
}

/// The plans of the stand-ins. On one GPU they read the experts' weights as the file has them,
/// numbers of 32 bits: the card's form is one of FP4's bytes, which the tiny model has none of. On
/// several the model's own lines say how they share the work.
fn plans_in_floats(
    _: ConfigReader,
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let on = if at.devices.len() == 1 {
        Parallelism::ONE
    } else {
        Parallelism::of(&[GPUS], LINES)
    };
    plans_on_gpus(m, &on, catalog, at).map_err(|e| format!("plan builder: {e:?}"))
}
