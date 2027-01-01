//! **The small Llama cut by its model graph into eight ranks** ([`LlamaInRanks`]), a chip each, as
//! `engines/llama31/tpu` cuts Llama. Its files and its words are those of [`crate::model`], its
//! programs [`contracts`] and their table [`table`]; here is how each program's arrays lie on the
//! chips. A program cuts nothing: every array lies whole on the chip of its rank, and Coral checks
//! the cut. A server takes it with its units merged ([`crate::merged::Merged`]).
use crate::model::{self, WordProgram, WordsTold};
use crate::small::{KeptStore, SmallModel};
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_model_llama31::Llama31;
use crate::texts::{plans_cut, Emitted, CHIPS};
use coral_kernel_tpu::catalog::offer::ranks::rank_of;
use coral_model_llama31::tp2::HALVES;
use coral_plan_schema::binary::{Binary, BinaryParam, BinaryParamKind};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire};
use coral_plan_schema::program::ProgramPlaceWire::{OnChip, Whole};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::halves::Parallelism;
use coral_planner_lm::plan::Plans;
use std::sync::{LazyLock, OnceLock};

pub mod contracts;
pub mod table;
pub mod twin;

/// Positions of a page.
pub const PAGE: usize = 4;
/// The most requests that a table holds: as many as the served one, since the mesh's constants say
/// it.
pub const MAX_SLOTS: usize = 32;
/// The pages of the pool.
pub const MOST_PAGES: usize = 64;
/// The longest request, in positions.
pub const MAX_LEN: usize = 64;
/// The most rows of a step.
pub const MOST_ROWS: usize = 32;
/// The most requests of a step.
pub const MOST_REQUESTS: usize = 8;

/// The small Llama by plans of eight ranks.
pub struct LlamaInRanks;

static EMITTED: OnceLock<Vec<Emitted>> = OnceLock::new();

/// The type of the argument `name` whose numbers are of `format`: the weights of products and norms
/// are numbers. What a program only copies is the bits of its numbers, since the chips turn the
/// smallest floats that they copy into 0: the rows of a table, and what passes between programs.
fn element(format: &str, name: &str) -> ElementWire {
    match (format, name) {
        ("bf16", "w") => ElementWire::Bf16,
        ("bf16", _) => ElementWire::U16,
        ("i32", _) => ElementWire::I32,
        ("i64", _) => ElementWire::I64,
        ("u32", _) => ElementWire::U32,
        (f, _) => panic!("{name}: {f}"),
    }
}

/// The shape of the argument `slot`, without its rank's number, of a program of the operator
/// `stem`, whose page table has `lists` rows. A row has its numbers in one dimension.
fn shape(b: &Binary, stem: &str, slot: &str, lists: usize) -> Vec<u64> {
    let n = |name: &str| {
        let of = b.consts.iter().find(|c| c.0 == name);
        of.unwrap_or_else(|| panic!("{} has no {name}", b.entry)).1 as u64
    };
    let r = n("ROWS");
    let row = |width| vec![r, width];
    match (stem, slot) {
        ("feed", "last") => vec![n("KEPT")],
        ("feed", _) => vec![r],
        // The picks that chip 0 keeps for the next step, of which a step writes the first.
        ("heads" | "picked", "out")
            if ["_once_", "_greedy_"].iter().any(|n| b.entry.contains(n)) =>
        {
            vec![twin::KEPT as u64]
        }
        // What the host writes for a step.
        (_, "tok" | "pos" | "slots" | "pick_rows") => vec![r],
        (_, "words") => row(7),
        ("attend", "table") => vec![lists as u64, n("TABLE_ROW")],
        ("attend", "lens") => vec![n("REQUESTS")],
        ("attend", "starts") => vec![n("REQUESTS") + 1],
        ("embed", "table") => vec![n("VOCAB"), n("WIDTH")],
        ("angles", "table") => vec![n("TABLE_ROWS"), 2 * n("HALF")],
        ("angles", _) => row(2 * n("HALF")),
        ("norm", "w") => vec![n("WIDTH")],
        ("embed" | "norm" | "add" | "gate", _) => row(n("WIDTH")),
        ("picked", "x") => vec![n("OF_ROWS"), n("K")],
        ("heads" | "picked", "out") => vec![r],
        ("product" | "products" | "heads" | "picked", "w") => vec![n("N"), n("K")],
        ("product" | "products" | "heads" | "picked", "x" | "k") => row(n("K")),
        ("product" | "products", "y") => row(n("N")),
        ("turn", "cos" | "sin") => row(n("HEAD")),
        ("turn" | "attend", "x" | "y" | "q" | "out") => row(n("HEADS") * n("HEAD")),
        ("keep", "k" | "v") => row(n("KV_HEADS") * n("HEAD")),
        ("keep" | "attend", "pool") => {
            vec![n("PAGES"), n("PAGE"), 2, n("KV_HEADS"), n("HEAD")]
        }
        _ => panic!("{}: the shape of {slot} is not known", b.entry),
    }
}

/// The array of the argument `p` of `b`. The number that its name ends in is its rank, and that
/// rank's chip has it whole; one without a number is a table of the host's, whole on every chip. A
/// page table has `lists` rows.
fn array_on(b: &Binary, p: &BinaryParam, lists: usize) -> ProgramArrayWire {
    let BinaryParamKind::PtrTo(f) = p.kind else {
        panic!("{}: {} is no address", b.entry, p.name)
    };
    let of_all = b.entry.strip_prefix("all8_").unwrap_or(b.entry);
    let stem = of_all.split('_').next().unwrap_or_default();
    let slot = p.name.trim_end_matches(|c: char| c.is_ascii_digit());
    let chip = |rank| u32::try_from(rank).unwrap_or_else(|_| panic!("{}: rank {rank}", b.entry));
    ProgramArrayWire {
        element: element(f.name(), slot),
        shape: shape(b, stem, slot, lists),
        place: rank_of(p.name).map_or(Whole, |rank| OnChip(chip(rank))),
    }
}

/// The pool of a rank, of `pages` pages of `page` positions and one key and value head. The plans
/// of this model set no page aside, so page 0 is a request's as any other.
fn pool_of(pages: u64, page: u64) -> Vec<KeptStore> {
    let dims = [pages, page, 2, 1, contracts::POOL.HEAD as u64];
    vec![KeptStore {
        of: ArrayType {
            element: Element::U16,
            dims: dims.to_vec(),
        },
        entry_dims: 2,
        dealt: false,
        first_is_nobodys: false,
    }]
}

impl SmallModel for LlamaInRanks {
    type Kernels = table::RanksKernels;

    const NAME: &'static str = "tpu-sim-ranks";
    const PROGRAMS: &'static [&'static [&'static Binary]] = contracts::PROGRAMS;
    const PAGES: u64 = MOST_PAGES as u64;
    const PAGE_ROWS: u64 = PAGE as u64;
    const SLOTS: u64 = MAX_SLOTS as u64;
    const STATES: Option<u64> = None;
    const RANKS: usize = CHIPS as usize;

    fn config() -> &'static str {
        model::CONFIG
    }

    fn family() -> &'static dyn TokenFamily {
        &Llama31
    }

    fn model() -> TokenModel {
        model::token_model()
    }

    fn catalog() -> KernelCatalogWire {
        table::catalog()
    }

    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        let cut = Parallelism::of(&[Self::RANKS], &HALVES);
        plans_cut(&cut, model, catalog, at)
    }

    fn checkpoint() -> Vec<u8> {
        model::file_of(model::weights())
    }

    fn arrays(b: &Binary) -> Vec<ProgramArrayWire> {
        b.params.iter().map(|p| array_on(b, p, MAX_SLOTS)).collect()
    }

    fn stores() -> Vec<KeptStore> {
        pool_of(Self::PAGES, Self::PAGE_ROWS)
    }

    fn emitted() -> &'static OnceLock<Vec<Emitted>> {
        &EMITTED
    }

    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
        static BOTH: LazyLock<[WordProgram; 2]> =
            LazyLock::new(|| [false, true].map(WordProgram::new));
        BOTH[usize::from(rounds)].told(prompt, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texts::all_of;

    /// **Nothing is cut inside a program**: each result lies whole on one chip, and every chip has
    /// as many as the others.
    #[test]
    fn every_program_gives_each_chip_as_much() {
        let all = all_of::<LlamaInRanks>();
        assert_eq!(
            all.len(),
            contracts::PROGRAMS.iter().map(|l| l.len()).sum::<usize>()
        );
        assert!(!all.is_empty(), "no text is held");
        for p in all {
            let mut chips = [0; CHIPS as usize];
            for g in &p.wire.gives {
                let OnChip(c) = g.array.place else {
                    panic!("{}: a result on several chips", p.name)
                };
                chips[c as usize] += 1;
            }
            assert!(
                chips[0] > 0 && chips == [chips[0]; CHIPS as usize],
                "{}: {chips:?}",
                p.name
            );
        }
    }
}
