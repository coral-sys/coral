//! **The small Gemma 3 cut by its model graph into eight ranks** ([`GemmaInRanks`]), as
//! `engines/gemma3/tpu` cuts Gemma 3 27B: layers that see the whole text and layers with a window,
//! each kind with a store of pages of its own, the embedding cut by its rows, a token that the
//! next step can take on the chips, and a second plan of each size for steps in which nobody draws.
//! Its contracts are the mesh's with small numbers ([`contracts`]). Each step is one program, and
//! one that takes prompts has a second for the head ([`GemmaWhole`]).
//!
//! There is a second such model ([`GemmaTwoWindows`]): one of its layers reads less far back, from
//! a store of its own ([`two_windows`]).
use crate::merged::{InRanks, Merged, Reach};
use crate::model::{file_of, WordsTold};
use crate::small::{Fed, KeptStore, SmallModel};
use crate::table::{kernel, Row};
use crate::texts::{self, plans_cut, Emitted, CHIPS};
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_kernel_tpu::catalog::offer::ranks::{self, rank_of};
use coral_kernel_tpu::catalog::offer::{said, OfferedRow, RowNumbers, RowSaid, RowSizes};
use coral_kernel_tpu::catalog::{catalog_without, HeadChoice};
use coral_kernel_tpu::offered;
use coral_kernel_tpu::pools::{paired, PairedKv};
use coral_lowering_stablehlo::calls::{plain_on, Generation, PinnedCalls};
use coral_made_up::{MadeUp, MadeUpAnswer, Question};
use coral_model_gemma3::graph::{Gemma3Window, HALVES};
use coral_plan_contract_builders::card::of_card;
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_schema::binary::{Binary, BinaryParam, BinaryParamKind};
use coral_plan_schema::config::{ConfigReader, ModelError};
use coral_plan_schema::declared::CardKernel;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::program::ProgramPlaceWire::{OnChip, Whole};
use coral_plan_schema::program::{ElementWire, ProgramArrayWire};
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::halves::Parallelism;
use coral_planner_lm::plan::{with_twins, PlanRole, Plans};
use coral_server_startup::Application;
use std::marker::PhantomData;
use std::sync::{LazyLock, OnceLock};

pub mod contracts;
pub mod model;
pub mod programs;
pub mod two_windows;
use contracts::*;

/// Positions of a page.
pub const PAGE: usize = 4;
/// The most requests that a table holds.
pub const MAX_SLOTS: usize = 8;
/// The pages of the two stores: of the layers that see the whole text, and of those with a window.
pub const STORES: [usize; 2] = [192, 80];
/// The window store's pages beside those that the requests count on, with one step under way and
/// with two: 6 are for each of the 8, a window's four and one at each end, and 4 for the prompts of
/// a step. With two steps under way a third is composed meanwhile, and each has its 4.
pub const WINDOW_KEPT: [u32; 2] = [28, 20];
/// The longest request, in positions.
pub const MAX_LEN: usize = 128;

/// A rank's pool of a layer that sees the whole text: 4 query heads over 2 key heads of 8 numbers.
pub const WHOLE: PairedKv = paired(4, 2, 8, PAGE, MAX_LEN, MAX_SLOTS);
/// The same of a layer with a window, whose table lists a request's last 16 pages.
pub const SLID: PairedKv = PairedKv {
    TABLE_ROW: 16,
    ..WHOLE
};

const fn size(requests: u64, tokens: u64) -> BatchBucketWire {
    BatchBucketWire { requests, tokens }
}

/// The step sizes: a row of each of up to 4 or 8 requests, and up to 16 rows, as many as the window
/// has places, of answers and prompts.
pub const SIZES: &[BatchBucketWire] = &[size(4, 4), size(8, 8), size(8, 16)];

const ROWS: i64 = 16;
const REQUESTS: i64 = MAX_SLOTS as i64;

/// The contracts, sorted by name, each with the most of each size.
const KERNELS: &[CardKernel] = &[
    kernel(&all_adds::TEXT, &[ROWS]),
    kernel(&all_angles::TEXT, &[ROWS]),
    kernel(
        &all_attend_scaled::TEXT,
        &[ROWS, REQUESTS, STORES[0] as i64],
    ),
    kernel(&all_attend_slid::TEXT, &[ROWS, REQUESTS, STORES[1] as i64]),
    kernel(&all_embeds_fed_by_rows::TEXT, &[ROWS]),
    kernel(&all_feeds_once::TEXT, &[ROWS, REQUESTS]),
    kernel(&all_gelu_gates::TEXT, &[ROWS]),
    kernel(&all_heads_greedy::TEXT, &[REQUESTS]),
    kernel(&all_heads_once::TEXT, &[REQUESTS]),
    kernel(&all_keep::TEXT, &[ROWS, REQUESTS, STORES[0] as i64]),
    kernel(&all_keep_slid::TEXT, &[ROWS, REQUESTS, STORES[1] as i64]),
    kernel(&all_norms_of_heads::TEXT, &[ROWS]),
    kernel(&all_norms_plus_one::TEXT, &[ROWS]),
    kernel(&all_picked_heads_greedy_plus_one::TEXT, &[REQUESTS, ROWS]),
    kernel(&all_picked_heads_once_plus_one::TEXT, &[REQUESTS, ROWS]),
    kernel(&all_products::TEXT, &[ROWS]),
    kernel(&all_products_summed::TEXT, &[ROWS]),
    kernel(&all_scales::TEXT, &[ROWS]),
    kernel(&all_turn::TEXT, &[ROWS]),
];

fn digest_of<W: Windows>(name: &str) -> Option<[u8; 32]> {
    texts::digest_in::<InRanksOf<W>>(name)
}

/// What a startup asks of this table.
pub struct GemmaAnswer<W>(Question, PhantomData<W>);

impl<W> From<Question> for GemmaAnswer<W> {
    fn from(question: Question) -> Self {
        GemmaAnswer(question, PhantomData)
    }
}

impl<W: Windows> From<GemmaAnswer<W>> for MadeUpAnswer {
    fn from(GemmaAnswer(q, _): GemmaAnswer<W>) -> Self {
        let found = of_card(KERNELS, digest_of::<W>, &q.name, q.variant, &q.args);
        MadeUpAnswer {
            target: "tpu:v5e",
            kernel: found.and_then(kernel_of),
        }
    }
}

/// Row `$row` of a contract that counts the live rows alone, whose program's digest `$digest`
/// gives.
macro_rules! by_rows_of {
    ($digest:path, $contract:ident, $row:literal) => {
        offered!($digest, RowSizes::Any, |n| {
            n.live("ROWS")
                .and_then(|(live, rows)| $contract::variant($row, live, rows))
        })
    };
}

/// That of the Gemma with the windows `W`.
macro_rules! by_rows {
    ($contract:ident, $row:literal) => {
        by_rows_of!(digest_of::<W>, $contract, $row)
    };
}

/// The row of a contract over a store of `$pages` pages.
macro_rules! over_pages {
    ($n:ident, $contract:ident, $pages:expr) => {
        over_pages!($n, $contract, 0, $pages)
    };
    ($n:ident, $contract:ident, $row:literal, $pages:expr) => {{
        let ((live, rows), (requests, reqs)) = ($n.live("ROWS")?, $n.live("REQS")?);
        let (pages, slots) = ($n.param("pages")?, $n.param("slots")?);
        $contract::variant($row, live, rows, requests, reqs, pages, $pages, slots)?
    }};
}

pub mod pictures;

/// The store: into the pool of a layer whose old pages leave, or into the other.
fn keeps_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    if n.steps_kept().is_some() {
        said(&over_pages!(n, all_keep_slid, STORES[1]))
    } else {
        said(&over_pages!(n, all_keep, STORES[0]))
    }
}

fn attends_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    said(&over_pages!(n, all_attend_scaled, STORES[0]))
}

fn attends_slid_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    let row = over_pages!(n, all_attend_slid, STORES[1]);
    n.keeps(row.WINDOW)?;
    said(&row)
}

/// The attention that reads less far back than its store keeps.
fn attends_short_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    n.keeps(model::WINDOW)?;
    said(&over_pages!(n, all_attend_slid, 1, STORES[1]))
}

fn feed_row(n: RowNumbers<'_, '_>) -> Row<all_feeds_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_feeds_once::variant(0, live, rows, n.param("prev")?, MAX_SLOTS)
}

fn head_row(n: RowNumbers<'_, '_>) -> Row<all_heads_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_once::variant(0, live, rows)
}

fn greedy_row(n: RowNumbers<'_, '_>) -> Row<all_heads_greedy::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_greedy::variant(0, live, rows)
}

fn picked_greedy_row(n: RowNumbers<'_, '_>) -> Row<all_picked_heads_greedy_plus_one::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_greedy_plus_one::variant(0, picked, picks, live, rows)
}

fn picked_row(n: RowNumbers<'_, '_>) -> Row<all_picked_heads_once_plus_one::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_once_plus_one::variant(0, picked, picks, live, rows)
}

impl<W: Windows> InRanksOf<W> {
    /// The rows that a plan builder is offered.
    const ROWS: &'static [OfferedRow] = &[
        offered!(digest_of::<W>, RowSizes::Any, |n| feed_row(n)),
        by_rows!(all_embeds_fed_by_rows, 0),
        by_rows!(all_scales, 0),
        by_rows!(all_norms_plus_one, 0),
        by_rows!(all_products, 0),
        by_rows!(all_products, 1),
        by_rows!(all_norms_of_heads, 0),
        by_rows!(all_norms_of_heads, 1),
        by_rows!(all_angles, 0),
        by_rows!(all_turn, 0),
        by_rows!(all_turn, 1),
        offered!(digest_of::<W>, RowSizes::Any, keeps_row),
        offered!(digest_of::<W>, RowSizes::Any, attends_row),
        offered!(digest_of::<W>, RowSizes::Any, attends_slid_row),
        by_rows!(all_products_summed, 0),
        by_rows!(all_products_summed, 1),
        by_rows!(all_adds, 0),
        by_rows!(all_gelu_gates, 0),
        offered!(digest_of::<W>, RowSizes::OneRowEach, |n| head_row(n)),
        offered!(digest_of::<W>, RowSizes::SeveralRows, |n| picked_row(n)),
        offered!(digest_of::<W>, RowSizes::OneRowEach, |n| greedy_row(n)),
        offered!(
            digest_of::<W>,
            RowSizes::SeveralRows,
            |n| picked_greedy_row(n)
        ),
    ];

    /// The row of the attention that reads less far back than its store keeps, which a model with
    /// one window has not.
    const SHORT: &'static [OfferedRow] =
        &[offered!(digest_of::<W>, RowSizes::Any, attends_short_row)];

    const ALL: &'static [&'static [OfferedRow]] = &[Self::ROWS, Self::SHORT];

    fn offered() -> &'static [&'static [OfferedRow]] {
        &Self::ALL[..W::STORES]
    }
}

/// The array of the argument `p` of `b`. The number that its name ends in is its rank, and that
/// rank's chip has it whole; one without a number is a table of the host's, whole on every chip.
/// The weights that products and norms read are numbers, the embedding among them since the head
/// reads it too; what is only copied is the bits of its numbers.
fn array_of(b: &Binary, p: &BinaryParam) -> ProgramArrayWire {
    let BinaryParamKind::PtrTo(f) = p.kind else {
        panic!("{}: {} is no address", b.entry, p.name)
    };
    let slot = p.name.trim_end_matches(|c: char| c.is_ascii_digit());
    let has = |name: &str| b.consts.iter().find(|c| c.0 == name).map(|c| c.1 as u64);
    let n = |name: &str| has(name).unwrap_or_else(|| panic!("{} has no {name}", b.entry));
    let (r, is) = (n("ROWS"), |stem: &str| b.entry.starts_with(stem));
    let element = match (f.name(), slot) {
        ("bf16", "w" | "held") => ElementWire::Bf16,
        ("bf16", "table") if has("VOCAB").is_some() => ElementWire::Bf16,
        ("bf16", _) => ElementWire::U16,
        ("i32", _) => ElementWire::I32,
        ("i64", _) => ElementWire::I64,
        ("u32", _) => ElementWire::U32,
        (f, _) => panic!("{slot}: {f}"),
    };
    // The numbers of a row's heads, or of the row.
    let row = || has("WIDTH").unwrap_or_else(|| n("HEADS") * n("HEAD"));
    let shape = match slot {
        "leaf" | "has" | "src" | "tok" | "at" | "high" | "pos" | "slots" | "pick_rows" => vec![r],
        "table" if has("VOCAB").is_some() => vec![n("VOCAB"), n("WIDTH")],
        "kept" => vec![n("UNITS") * n("AUXILIARY"), n("WIDTH")],
        "last" => vec![n("KEPT")],
        "held" => vec![n("HELD"), n("WIDTH")],
        "words" => vec![r, 7],
        "table" if has("HALF").is_some() => vec![n("TABLE_ROWS"), 2 * n("HALF")],
        "table" => vec![n("REQUESTS"), n("TABLE_ROW")],
        "lens" | "listed" => vec![n("REQUESTS")],
        "starts" => vec![n("REQUESTS") + 1],
        "pool" => vec![n("PAGES"), n("PAGE"), 2, n("KV_HEADS"), n("HEAD")],
        "cos" | "sin" => vec![r, has("HALF").map_or_else(|| n("HEAD"), |h| 2 * h)],
        "w" => has("K").map_or_else(|| vec![n("HEAD")], |k| vec![n("N"), k]),
        "k" | "v" if has("KV_HEADS").is_some() => vec![r, n("KV_HEADS") * n("HEAD")],
        "x" if has("OF_ROWS").is_some() => vec![n("OF_ROWS"), n("K")],
        "x" | "k" if has("K").is_some() => vec![r, n("K")],
        // The picks that chip 0 keeps for the next step, of which a step writes the first.
        "out" if is("all8_heads_sampled") || is("all8_heads_greedy_unfed") => vec![r],
        "out" if is("all8_picked_heads_sampled") || is("all8_picked_heads_greedy_unfed") => {
            vec![r]
        }
        "out" if is("all8_heads") || is("all8_picked") => vec![MAX_SLOTS as u64],
        "y" if has("N").is_some() => vec![r, n("N")],
        "x" | "y" | "a" | "b" | "q" | "out" | "gate" | "up" => vec![r, row()],
        _ => panic!("{}: the shape of {slot} is not known", b.entry),
    };
    let chip = |rank| u32::try_from(rank).unwrap_or_else(|_| panic!("{}: rank {rank}", b.entry));
    ProgramArrayWire {
        element,
        shape,
        place: rank_of(p.name).map_or(Whole, |rank| OnChip(chip(rank))),
    }
}

/// What a small Gemma has of its own: how far back its layers with a window read, and from how many
/// stores.
pub trait Windows: Send + Sync + 'static {
    /// The names of its target, and of the one whose units are merged.
    const NAMES: [&'static str; 2];
    /// Its programs, by operator.
    const PROGRAMS: &'static [&'static [&'static Binary]];
    /// How many stores its layers with a window have.
    const STORES: usize;

    /// What reads its `config.json`, with the token of the step before.
    fn family() -> &'static dyn TokenFamily;
    /// The model of that file.
    ///
    /// # Errors
    /// The family's own word.
    fn read(source: ConfigReader) -> Result<TokenModel, ModelError>;
    /// The separate programs that say its words, without rounding and with it.
    fn words() -> &'static [model::WordProgram; 2];
    /// The places of its texts: of a unit an operator, of merged units, and of whole steps.
    fn texts() -> &'static [OnceLock<Vec<Emitted>>; 3];
}

/// The windows of Gemma 3: each layer that has one reads as far back as the others.
pub struct OneWindow;

impl Windows for OneWindow {
    const NAMES: [&'static str; 2] = ["tpu-sim-gemma", "tpu-sim-gemma-merged"];
    const PROGRAMS: &'static [&'static [&'static Binary]] = programs::PROGRAMS;
    const STORES: usize = 1;

    fn family() -> &'static dyn TokenFamily {
        &Fed(Gemma3Window)
    }

    fn read(source: ConfigReader) -> Result<TokenModel, ModelError> {
        Gemma3Window.read(source)
    }

    fn words() -> &'static [model::WordProgram; 2] {
        static BOTH: LazyLock<[model::WordProgram; 2]> =
            LazyLock::new(|| [false, true].map(|r| model::WordProgram::new(r, model::WINDOW)));
        &BOTH
    }

    fn texts() -> &'static [OnceLock<Vec<Emitted>>; 3] {
        static ALL: [OnceLock<Vec<Emitted>>; 3] = [const { OnceLock::new() }; 3];
        &ALL
    }
}

/// A small Gemma over eight ranks, with the windows `W`.
pub struct InRanksOf<W>(PhantomData<W>);

/// The small Gemma over eight ranks.
pub type GemmaInRanks = InRanksOf<OneWindow>;

/// Every step as one program as far as its rows are the same: its head over picked rows is another.
pub struct StepsWhole;

impl Reach for StepsWhole {
    fn far(_: &PlanRole) -> Merging {
        Merging::WholeStep
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
}

/// It as a server takes it.
pub type GemmaWhole = Merged<GemmaInRanks, StepsWhole>;

/// The one with two stores behind windows, as a server takes it.
pub type GemmaTwoWindows = Merged<InRanksOf<two_windows::TwoWindows>, StepsWhole>;

impl<W: Windows> InRanks for InRanksOf<W> {
    const MERGED: &'static str = W::NAMES[1];
    fn merged() -> &'static OnceLock<Vec<Emitted>> {
        &W::texts()[1]
    }
    fn whole() -> &'static OnceLock<Vec<Emitted>> {
        &W::texts()[2]
    }
}

impl<W: Windows> SmallModel for InRanksOf<W> {
    type Kernels = MadeUp<GemmaAnswer<W>>;

    const NAME: &'static str = W::NAMES[0];
    const PROGRAMS: &'static [&'static [&'static Binary]] = W::PROGRAMS;
    const PAGES: u64 = STORES[0] as u64;
    const WINDOW: Option<(u64, u32)> = Some((STORES[1] as u64, WINDOW_KEPT[0]));
    const WINDOWS: usize = W::STORES;
    const PAGE_ROWS: u64 = PAGE as u64;
    const SLOTS: u64 = MAX_SLOTS as u64;
    const STATES: Option<u64> = None;
    const RANKS: usize = CHIPS as usize;

    fn served() -> Application {
        coral_gemma3_tpu::tpu_gemma3()
    }

    fn config() -> &'static str {
        model::CONFIG
    }

    fn family() -> &'static dyn TokenFamily {
        W::family()
    }

    fn model() -> TokenModel {
        let source = read_config(model::CONFIG.as_bytes()).unwrap_or_else(|e| panic!("{e:?}"));
        let read = W::read(source).unwrap_or_else(|e| panic!("{e:?}"));
        read.fed().expect("a model that can take the edge")
    }

    fn catalog() -> KernelCatalogWire {
        ranks::catalog(Self::offered(), SIZES)
    }

    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        // The first rank alone chooses the tokens, by the program of all.
        let cut = Parallelism::of(&[Self::RANKS], &HALVES);
        // Each size has a plan of each of the two heads, as the target is to have.
        let cut = cut.on_one_device(&[], &[]);
        let of = |other| plans_cut(&cut, model, &catalog_without(catalog, other), at);
        with_twins(of(HeadChoice::Greedy)?, of(HeadChoice::Sampled)?)
    }

    fn checkpoint() -> Vec<u8> {
        file_of(model::weights())
    }

    fn arrays(b: &Binary) -> Vec<ProgramArrayWire> {
        b.params.iter().map(|p| array_of(b, p)).collect()
    }

    fn stores() -> Vec<KeptStore> {
        let of = |pages: usize| KeptStore {
            of: ArrayType {
                element: Element::U16,
                dims: [pages, PAGE, 2, WHOLE.KV_HEADS, WHOLE.HEAD]
                    .map(|n| n as u64)
                    .to_vec(),
            },
            entry_dims: 2,
            dealt: false,
            first_is_nobodys: false,
        };
        STORES.map(of).into()
    }

    fn emitted() -> &'static OnceLock<Vec<Emitted>> {
        &W::texts()[0]
    }

    /// Plain operations, since no kernel of a v6e server has the small shapes, in the form for
    /// those chips: the store promises that no slot comes twice.
    fn calls() -> PinnedCalls {
        plain_on(Generation::V6e)
    }

    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
        W::words()[usize::from(rounds)].told(prompt, n)
    }
}

#[cfg(test)]
mod tests {
    use super::two_windows::TwoWindows;
    use super::*;
    use crate::table::against;

    fn offers<W: Windows>(rows: usize) {
        let of = InRanksOf::<W>::offered();
        assert_eq!(ranks::faults(of, SIZES), Vec::<String>::new());
        let catalog = InRanksOf::<W>::catalog();
        assert_eq!(of.iter().map(|o| o.len()).sum::<usize>(), rows);
        assert_eq!(catalog.entries.len(), rows);
        assert_eq!(catalog.unmade(), vec![]);
    }

    /// Every row gives an entry, and each entry its contract.
    #[test]
    fn every_row_is_offered() {
        let one = InRanksOf::<OneWindow>::ROWS.len();
        assert!(one > 0);
        offers::<OneWindow>(one);
        offers::<TwoWindows>(one + 1);
    }

    /// The served table has none of these programs.
    #[test]
    fn the_served_table_has_none_of_these_programs() {
        against::served_has_none(TwoWindows::PROGRAMS);
    }
}
