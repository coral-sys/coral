//! **A small DeepSeek-V2 on the simulated mesh, its pages dealt to eight chips**
//! ([`DeepSeekInRanks`]). The start, the root, the chips and the server are those of the small
//! Llama; here are the model ([`model`]), its programs ([`contracts`]), their table ([`table`]),
//! and how each program's arrays lie on the chips. A server takes it with each step merged into one
//! program ([`WholeDeepSeek`]), as the served target does.
//!
//! A layer has one pool of latents and turned keys, and each chip holds an eighth of its pages.
//! The residual, the norms and the whole attention are one value, which each chip computes from
//! whole weights. The experts, the shared block and the dense one are cut by their inner numbers,
//! the router by its scores and the head by its tokens, with one choice of experts for all chips.
//!
//! **The step sizes are the served ones**, 32 to 2,048 rows with tables of 256 requests, and the
//! long ones again for 32. Every step can take its tokens from the picks of the step before, and
//! each size has two plans: one that samples, and one that takes the largest logit alone.
use crate::merged::{EveryStepWhole, InRanks, Merged};
use crate::model::WordsTold;
use crate::small::{Fed, KeptStore, SmallModel};
use crate::texts::{plans_cut, Emitted, CHIPS};
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_kernel_tpu::catalog::offer::ranks::rank_of;
use coral_kernel_tpu::catalog::HeadChoice;
use coral_kernel_tpu::pools::dealt as served;
pub use coral_kernel_tpu::pools::dealt::{STEPS, STEPS_OF_FEW, STEPS_OF_MANY};
use coral_llama31_tpu::{with_twins, without};
use coral_lowering_stablehlo::calls::{plain_on, Generation, PinnedCalls};
use coral_server_startup::Application;
use coral_plan_schema::binary::{Binary, BinaryParam, BinaryParamKind};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::program::ProgramPlaceWire::{OnChip, Whole};
use coral_plan_schema::program::{ElementWire, ProgramArrayWire};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use std::sync::OnceLock;

pub mod contracts;
pub mod model;
pub mod programs;
pub mod table;

/// Positions of a page.
pub const PAGE: usize = 4;
/// The requests that a table holds, and the picks that chip 0 keeps from step to step.
pub const REQUESTS: usize = served::REQUESTS;
/// The pages of the pool.
pub const PAGES: usize = 2048;
/// The positions that a list has pages for: 64 pages, for the longest request that the model takes.
/// A row's attention goes over all of them, so a longer list costs each step its length.
pub const MAX_LEN: usize = 256;

/// The shape of a chip's part of a pool: the positions of a page lie in pairs, as the served
/// program has them.
pub const POOL_SHAPE: [u64; 4] = [
    PAGES as u64 / contracts::PARTS as u64,
    PAGE as u64 / 2,
    2,
    contracts::POOL.CELL as u64,
];

/// The small DeepSeek by plans of eight chips, a unit an operator.
pub struct DeepSeekInRanks;

/// The small DeepSeek with one program a step.
pub type WholeDeepSeek = Merged<DeepSeekInRanks, EveryStepWhole>;

static EMITTED: OnceLock<Vec<Emitted>> = OnceLock::new();
static MERGED: OnceLock<Vec<Emitted>> = OnceLock::new();
static WHOLE: OnceLock<Vec<Emitted>> = OnceLock::new();

impl InRanks for DeepSeekInRanks {
    const MERGED: &'static str = "tpu-sim-deepseek-whole-steps";
    fn merged() -> &'static OnceLock<Vec<Emitted>> {
        &MERGED
    }
    fn whole() -> &'static OnceLock<Vec<Emitted>> {
        &WHOLE
    }
}

/// The shape of the argument `slot`, without its rank's number, of the program `b`, whose name goes
/// on behind `all8_` or `dealt8_` with `stem`. A row has its numbers in one dimension.
fn shape(b: &Binary, stem: &str, slot: &str) -> Vec<u64> {
    let n = |name: &str| {
        let of = b.consts.iter().find(|c| c.0 == name);
        of.unwrap_or_else(|| panic!("{} has no {name}", b.entry)).1 as u64
    };
    let row = |width| vec![n("ROWS"), width];
    let is = |name: &str| stem.starts_with(name);
    match slot {
        "tok" | "leaf" | "has" | "src" | "pos" | "pick_rows" | "slots" => return vec![n("ROWS")],
        "last" => return vec![n("KEPT")],
        "words" => return row(7),
        "lens" => return vec![n("REQUESTS")],
        "starts" => return vec![n("REQUESTS") + 1],
        "pool" => {
            let part = n("PAGES") / contracts::PARTS as u64;
            return vec![part, n("PAGE") / 2, 2, n("CELL")];
        }
        _ => {}
    }
    if is("embed_") {
        return match slot {
            "table" => vec![n("VOCAB"), n("WIDTH")],
            _ => row(n("WIDTH")),
        };
    }
    if is("angles_") {
        return match slot {
            "table" => vec![n("TABLE_ROWS"), 2 * n("HALF")],
            _ => row(n("HALF")),
        };
    }
    if is("last_norm_") {
        return match slot {
            "w" => vec![n("WIDTH")],
            _ => row(n("WIDTH")),
        };
    }
    if is("norm_") || is("add_") || is("gate_") {
        return match slot {
            "w" => vec![n("WIDTH")],
            _ => row(n("WIDTH")),
        };
    }
    if is("latent_in_") {
        return match slot {
            "kv" => row(n("LATENT") + n("ROPE")),
            "w" => vec![n("LATENT")],
            "cos" | "sin" => row(n("ROPE") / 2),
            _ => row(n("HEADS") * (n("NOPE") + n("ROPE"))),
        };
    }
    if is("attend_latent_") {
        return match slot {
            "q" => row(n("HEADS") * (n("NOPE") + n("ROPE"))),
            "w" => vec![n("HEADS") * (n("NOPE") + n("VALUE")), n("LATENT")],
            // The table has a row for each request that a server holds, not only for the step's.
            "table" => vec![REQUESTS as u64, n("TABLE_ROW")],
            _ => row(n("HEADS") * n("VALUE")),
        };
    }
    if is("product") || is("heads_") || is("picked_heads_") {
        return match slot {
            "w" => vec![n("N"), n("K")],
            "x" if is("picked_") => vec![n("OF_ROWS"), n("K")],
            // The picked rows, which stay on the chips too.
            "x" | "k" => row(n("K")),
            "y" => row(n("N")),
            // The words of the step, in the first rows of those that the chips keep.
            _ => vec![REQUESTS as u64],
        };
    }
    if is("routes_") {
        return match slot {
            "x" => row(n("K")),
            "w" => vec![n("N"), n("K")],
            _ => row(n("TOP_K")),
        };
    }
    if is("experts_shared_") {
        let (all, hidden, inner) = (n("EXPERTS"), n("HIDDEN"), n("INNER"));
        return match slot {
            "gate_up" => vec![all, 2, inner, hidden],
            "down" => vec![all, hidden, inner],
            "shared_gate" | "shared_up" => vec![n("SHARED"), hidden],
            "shared_down" => vec![hidden, n("SHARED")],
            "ids" | "weights" => row(n("TOP_K")),
            _ => row(hidden),
        };
    }
    panic!("{}: the shape of {slot} is not known", b.entry)
}

/// The type of the argument `name` whose numbers are of `format`. What passes from one program to
/// another and what comes back in place are bits; weights stay numbers.
fn element(format: &str, name: &str) -> ElementWire {
    const WEIGHTS: [&str; 7] = [
        "w",
        "table",
        "gate_up",
        "down",
        "shared_gate",
        "shared_up",
        "shared_down",
    ];
    match (format, name) {
        ("bf16", w) if WEIGHTS.contains(&w) => ElementWire::Bf16,
        ("bf16", _) => ElementWire::U16,
        ("f32", _) => ElementWire::U32,
        ("i32", _) => ElementWire::I32,
        ("i64", _) => ElementWire::I64,
        ("u32", _) => ElementWire::U32,
        (f, _) => panic!("{name}: {f}"),
    }
}

/// The array of the argument `p` of `b`: whole on the chip of the rank that its name ends in, or on
/// every chip where it names none.
fn array(b: &Binary, p: &BinaryParam) -> ProgramArrayWire {
    let BinaryParamKind::PtrTo(f) = p.kind else {
        panic!("{}: {} is no address", b.entry, p.name)
    };
    let dealt = b.entry.strip_prefix("dealt8_");
    let stem = dealt.or_else(|| b.entry.strip_prefix("all8_"));
    let stem = stem.unwrap_or(b.entry);
    let slot = p.name.trim_end_matches(|c: char| c.is_ascii_digit());
    let chip = |rank| u32::try_from(rank).unwrap_or_else(|_| panic!("{}: rank {rank}", b.entry));
    ProgramArrayWire {
        element: element(f.name(), slot),
        shape: shape(b, stem, slot),
        place: rank_of(p.name).map_or(Whole, |rank| OnChip(chip(rank))),
    }
}

impl SmallModel for DeepSeekInRanks {
    type Kernels = table::DeepSeekRanksKernels;

    const NAME: &'static str = "tpu-sim-deepseek-ranks";
    const PROGRAMS: &'static [&'static [&'static Binary]] = programs::PROGRAMS;
    const PAGES: u64 = PAGES as u64;
    const PAGE_ROWS: u64 = PAGE as u64;
    const SLOTS: u64 = REQUESTS as u64;
    const STATES: Option<u64> = None;
    const RANKS: usize = CHIPS as usize;
    /// The experts read the choice once, which the router gives on every chip, and the embedding
    /// the token, which the feed gives so: inside one program each is every chip's, and alone it
    /// lies on the first chip.
    const NEVER_ALONE: &'static [&'static str] = &["dealt8_embed_", "dealt8_experts_shared_"];

    fn served() -> Application {
        coral_deepseek2_tpu::tpu_deepseek2()
    }

    fn config() -> &'static str {
        model::CONFIG
    }

    fn family() -> &'static dyn TokenFamily {
        &Fed(model::OnSmallPool)
    }

    fn model() -> TokenModel {
        model::token_model().fed().expect("a model with the edge")
    }

    fn catalog() -> KernelCatalogWire {
        table::catalog()
    }

    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        // As the served target cuts it, a plan of each of the two heads at every size.
        let whole = coral_deepseek2_tpu::made_once(&model.graph);
        let cut = coral_deepseek2_tpu::over_ranks(&whole);
        let of = |other| plans_cut(&cut, model, &without(catalog, other), at);
        with_twins(of(HeadChoice::Greedy)?, of(HeadChoice::Sampled)?)
    }

    fn checkpoint() -> Vec<u8> {
        crate::model::file_of(model::weights())
    }

    fn arrays(b: &Binary) -> Vec<ProgramArrayWire> {
        b.params.iter().map(|p| array(b, p)).collect()
    }

    /// No kernel has the small shapes, so every operation is a plain one, in the form for v6e: the
    /// store promises what it does on those chips.
    fn calls() -> PinnedCalls {
        plain_on(Generation::V6e)
    }

    /// What a chip keeps: its part of a layer's pool.
    fn stores() -> Vec<KeptStore> {
        let of = ArrayType {
            element: Element::U16,
            dims: POOL_SHAPE.to_vec(),
        };
        vec![KeptStore {
            of,
            // The positions of a page lie in pairs.
            entry_dims: 3,
            dealt: true,
            first_is_nobodys: false,
        }]
    }

    fn emitted() -> &'static OnceLock<Vec<Emitted>> {
        &EMITTED
    }

    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
        model::told(rounds, prompt, n)
    }
}
