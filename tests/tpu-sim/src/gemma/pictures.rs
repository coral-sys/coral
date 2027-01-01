//! **The small Gemma 3 with pictures over eight ranks** ([`GemmaWithPictures`]), as
//! `engines/gemma3/tpu/src/pictures/plans.rs` has Gemma 3 27B with them: a step without a picture's
//! rows is one program, one that holds a picture's rows is a program a layer, and the encoder is
//! one program, which every rank runs whole and which writes the one kept picture. The host gives
//! every token. Its contracts are the mesh's with small numbers.
use super::*;
use crate::merged::GreedyFirst;
use coral_gemma3_tpu::pictures::picture_merging;
use coral_planner_lm::plan::one_place::point_at_the_one_place;
use coral_model_gemma3::pictures::{Gemma3Pictures, HALVES_WITH_PICTURES};
use coral_planner_lm::plan::halves::{plans_on_gpus_with_aux_inputs, AuxInputKernels};
use coral_plan_schema::declared::DeclaredWire;
use coral_planner_lm::plan::one_card::StepsKept;

pub mod contracts;
pub mod programs;
pub mod step_contracts;
pub mod steps;
use contracts::*;
use step_contracts::{
    all_attend_group, all_attend_group_slid, all_attend_slid, all_embeds_auxiliary,
    all_embeds_none_auxiliary, all_heads_greedy_unfed, all_heads_sampled, all_keep_slid,
    all_picked_heads_greedy_unfed_plus_one, all_picked_heads_plus_one,
    all_picture_projections_kept,
};

/// One picture a launch of the encoder.
const ONE_PICTURE: BatchBucketWire = size(1, 1);

/// The size of the steps that hold a picture's rows.
pub const STEPS_WITH_PICTURE: &[BatchBucketWire] = &[size(8, 16)];

/// The text's programs that these plans launch too.
const OF_THE_TEXT: &[&[&Binary]] = &[
    super::programs::NORM,
    super::programs::NORM_4,
    super::programs::NORM_2,
    super::programs::ADD,
    super::programs::PRODUCT_32,
    super::programs::PRODUCT_16,
    super::programs::SUMMED_32,
    super::programs::SUMMED_16,
    super::programs::ANGLES,
    super::programs::TURN_4,
    super::programs::TURN_2,
    super::programs::GELU_GATE,
    super::programs::KEEP,
    super::programs::KEEP_SLID,
    super::programs::ATTEND,
    super::programs::ATTEND_SLID,
];

/// Every program.
const PROGRAMS: [&[&Binary]; OF_THE_TEXT.len() + steps::ALL.len() + programs::ALL.len()] = {
    let mut all: [&[&Binary]; OF_THE_TEXT.len() + steps::ALL.len() + programs::ALL.len()] =
        [&[]; OF_THE_TEXT.len() + steps::ALL.len() + programs::ALL.len()];
    let lists = [OF_THE_TEXT, steps::ALL, programs::ALL];
    let (mut l, mut at) = (0, 0);
    while l < lists.len() {
        let mut i = 0;
        while i < lists[l].len() {
            all[at] = lists[l][i];
            (i, at) = (i + 1, at + 1);
        }
        l += 1;
    }
    all
};

/// The contracts, sorted by name, each with the most of each size.
const KERNELS: &[CardKernel] = &[
    kernel(&all_adds::TEXT, &[ROWS]),
    kernel(&all_angles::TEXT, &[ROWS]),
    kernel(&all_attend_group::TEXT, &[ROWS, REQUESTS, STORES[0] as i64]),
    kernel(
        &all_attend_group_slid::TEXT,
        &[ROWS, REQUESTS, STORES[1] as i64],
    ),
    kernel(
        &all_attend_scaled::TEXT,
        &[ROWS, REQUESTS, STORES[0] as i64],
    ),
    kernel(&all_attend_slid::TEXT, &[ROWS, REQUESTS, STORES[1] as i64]),
    kernel(&all_embeds_auxiliary::TEXT, &[ROWS]),
    kernel(&all_embeds_none_auxiliary::TEXT, &[ROWS]),
    kernel(&all_gelu_gates::TEXT, &[ROWS]),
    kernel(&all_heads_greedy_unfed::TEXT, &[REQUESTS]),
    kernel(&all_heads_sampled::TEXT, &[REQUESTS]),
    kernel(&all_keep::TEXT, &[ROWS, REQUESTS, STORES[0] as i64]),
    kernel(&all_keep_slid::TEXT, &[ROWS, REQUESTS, STORES[0] as i64]),
    kernel(&all_norms_of_heads::TEXT, &[ROWS]),
    kernel(&all_norms_plus_one::TEXT, &[ROWS]),
    kernel(
        &all_picked_heads_greedy_unfed_plus_one::TEXT,
        &[REQUESTS, ROWS],
    ),
    kernel(&all_picked_heads_plus_one::TEXT, &[REQUESTS, ROWS]),
    kernel(&all_picture_attends::TEXT, &[1]),
    kernel(&all_picture_biased_positions::TEXT, &[1]),
    kernel(&all_picture_biased_sums::TEXT, &[1]),
    kernel(&all_picture_biases::TEXT, &[1]),
    kernel(&all_picture_gelus::TEXT, &[1]),
    kernel(&all_picture_layer_norms::TEXT, &[1]),
    kernel(&all_picture_means::TEXT, &[1]),
    kernel(&all_picture_norms_plus_one::TEXT, &[1]),
    kernel(&all_picture_patches::TEXT, &[1]),
    kernel(&all_picture_products::TEXT, &[1]),
    kernel(&all_picture_projections::TEXT, &[1]),
    kernel(&all_picture_projections_kept::TEXT, &[1]),
    kernel(&all_products::TEXT, &[ROWS]),
    kernel(&all_products_summed::TEXT, &[ROWS]),
    kernel(&all_turn::TEXT, &[ROWS]),
];

fn digest_of(name: &str) -> Option<[u8; 32]> {
    texts::digest_in::<PicturesInRanks>(name)
}

/// Row `$row` of a contract that counts the live rows alone.
macro_rules! by_rows {
    ($contract:ident, $row:literal) => {
        by_rows_of!(digest_of, $contract, $row)
    };
}

fn declared(name: &str, variant: u64, sizes: &[i64]) -> Option<DeclaredWire> {
    of_card(KERNELS, digest_of, name, variant, sizes)
}

/// What a startup asks of this table.
pub struct PicturesAnswer(Question);

impl From<Question> for PicturesAnswer {
    fn from(question: Question) -> Self {
        PicturesAnswer(question)
    }
}

impl From<PicturesAnswer> for MadeUpAnswer {
    fn from(PicturesAnswer(q): PicturesAnswer) -> Self {
        let found = declared(&q.name, q.variant, &q.args);
        MadeUpAnswer {
            target: "tpu:v5e",
            kernel: found.and_then(kernel_of),
        }
    }
}

/// The store of a step without a picture, by the pool that asks.
fn keeps_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    if n.steps_kept().is_some() {
        said(&over_pages!(n, all_keep_slid, STORES[1]))
    } else {
        said(&over_pages!(n, all_keep, STORES[0]))
    }
}

/// Its attention. The operator's words are the same for both kinds of layers, so this is one row.
fn attends_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    if n.steps_kept().is_some() {
        let window = over_pages!(n, all_attend_slid, STORES[1]);
        n.keeps(window.WINDOW)?;
        said(&window)
    } else {
        said(&over_pages!(n, all_attend_scaled, STORES[0]))
    }
}

/// The store of a step with a picture: both attentions count from the first listed page.
fn keeps_group_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    if n.steps_kept().is_some() {
        said(&over_pages!(n, all_keep_slid, STORES[1]))
    } else {
        said(&over_pages!(n, all_keep_slid, 1, STORES[0]))
    }
}

/// Its attention.
fn attends_group_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    if n.steps_kept().is_some() {
        let window = over_pages!(n, all_attend_group_slid, STORES[1]);
        n.keeps(window.WINDOW)?;
        said(&window)
    } else {
        said(&over_pages!(n, all_attend_group, STORES[0]))
    }
}

fn head_row(n: RowNumbers<'_, '_>) -> Row<all_heads_sampled::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_sampled::variant(0, live, rows)
}

fn picked_row(n: RowNumbers<'_, '_>) -> Row<all_picked_heads_plus_one::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_plus_one::variant(0, picked, picks, live, rows)
}

fn greedy_row(n: RowNumbers<'_, '_>) -> Row<all_heads_greedy_unfed::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_greedy_unfed::variant(0, live, rows)
}

fn picked_greedy_row(
    n: RowNumbers<'_, '_>,
) -> Row<all_picked_heads_greedy_unfed_plus_one::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_greedy_unfed_plus_one::variant(0, picked, picks, live, rows)
}

/// A layer without its store and its attention, and the heads.
const OF_EVERY_STEP: &[OfferedRow] = &[
    by_rows!(all_norms_plus_one, 0),
    by_rows!(all_products, 0),
    by_rows!(all_products, 1),
    by_rows!(all_norms_of_heads, 0),
    by_rows!(all_norms_of_heads, 1),
    by_rows!(all_angles, 0),
    by_rows!(all_turn, 0),
    by_rows!(all_turn, 1),
    by_rows!(all_products_summed, 0),
    by_rows!(all_products_summed, 1),
    by_rows!(all_adds, 0),
    by_rows!(all_gelu_gates, 0),
    offered!(digest_of, RowSizes::SeveralRows, |n| picked_row(n)),
    offered!(digest_of, RowSizes::SeveralRows, |n| picked_greedy_row(n)),
];

/// What a step without a picture has besides.
const WITHOUT: &[OfferedRow] = &[
    by_rows!(all_embeds_none_auxiliary, 0),
    offered!(digest_of, RowSizes::Any, keeps_row),
    offered!(digest_of, RowSizes::Any, attends_row),
    offered!(digest_of, RowSizes::OneRowEach, |n| head_row(n)),
    offered!(digest_of, RowSizes::OneRowEach, |n| greedy_row(n)),
];

/// What a step with one has besides.
const WITH: &[OfferedRow] = &[
    by_rows!(all_embeds_auxiliary, 0),
    offered!(digest_of, RowSizes::Any, keeps_group_row),
    offered!(digest_of, RowSizes::Any, attends_group_row),
];

/// A bias and a second sum behind it: the patches' positions at the start of the encoder, and in a
/// layer what its part read. The first operand of the second sum says which.
fn biased_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    let first = match n {
        RowNumbers::Unasked(_) => true,
        RowNumbers::Need(need) => match &need.ops[..] {
            [_, biased, sum, ..] => sum.inputs.first().map(|i| i.base) == Some(biased.node.base),
            _ => return Err("the need has fewer operations than the entry covers"),
        },
    };
    if first {
        said(&all_picture_biased_positions::variant(0, live, rows)?)
    } else {
        said(&all_picture_biased_sums::variant(0, live, rows)?)
    }
}

/// The encoder's rows, in its order.
const ENCODER: &[OfferedRow] = &[
    by_rows!(all_picture_patches, 0),
    by_rows!(all_picture_products, 0),
    offered!(digest_of, RowSizes::Any, biased_row),
    by_rows!(all_picture_layer_norms, 0),
    by_rows!(all_picture_products, 1),
    by_rows!(all_picture_biases, 0),
    by_rows!(all_picture_attends, 0),
    by_rows!(all_picture_products, 2),
    by_rows!(all_picture_biases, 1),
    by_rows!(all_picture_gelus, 0),
    by_rows!(all_picture_products, 3),
    by_rows!(all_picture_means, 0),
    by_rows!(all_picture_norms_plus_one, 0),
    by_rows!(all_picture_projections, 0),
];

/// The array of the argument `p` of the encoder's program `b`. A picture is one row of a table of
/// pictures, and so is each value between two operators; the rows that the last product gives are
/// as many as the text has places.
fn array_of_the_encoder(b: &Binary, p: &BinaryParam) -> ProgramArrayWire {
    let n = |name: &str| {
        let of = b.consts.iter().find(|c| c.0 == name);
        of.unwrap_or_else(|| panic!("{} has no {name}", b.entry)).1 as u64
    };
    let slot = p.name.trim_end_matches(|c: char| c.is_ascii_digit());
    let is = |stem: &str| b.entry["all8_picture_".len()..].starts_with(stem);
    let row = |numbers: u64| (ElementWire::U16, vec![1, numbers]);
    let weight = |shape: &[u64]| (ElementWire::Bf16, shape.to_vec());
    let points = || n("CHANNELS") * (n("GRID") * n("PATCH")).pow(2);
    let (element, shape) = match slot {
        "picture" => (ElementWire::U8, vec![1, points()]),
        "y" if is("patches") => row(points()),
        "x" if is("product") || is("projection") => row(n("PLACES") * n("K")),
        "w" if is("product") => weight(&[n("N"), n("K")]),
        "y" if is("product") => row(n("PLACES") * n("N")),
        "w" if is("projection") => weight(&[n("K"), n("N")]),
        "y" if is("projection") => (ElementWire::U16, vec![n("PLACES"), n("N")]),
        "p" => weight(&[n("PLACES"), n("WIDTH")]),
        "b" | "w" | "c" => weight(&[n("WIDTH")]),
        "q" | "k" | "v" | "out" => row(n("PLACES") * n("HEADS") * n("HEAD")),
        "x" if is("mean") => row((n("SIDE") * n("BLOCK")).pow(2) * n("WIDTH")),
        "y" if is("mean") => row(n("SIDE").pow(2) * n("WIDTH")),
        "x" | "y" | "a" => row(n("PLACES") * n("WIDTH")),
        _ => panic!("{}: the array of {slot} is not known", b.entry),
    };
    ProgramArrayWire {
        element,
        shape,
        place: rank_of(p.name).map_or(Whole, |rank| OnChip(rank as u32)),
    }
}

/// The small Gemma with pictures over eight ranks, a unit an operator.
pub struct PicturesInRanks;

static EMITTED: OnceLock<Vec<Emitted>> = OnceLock::new();
static MERGED: OnceLock<Vec<Emitted>> = OnceLock::new();
static STEPS: OnceLock<Vec<Emitted>> = OnceLock::new();

/// As far as the target merges them.
pub struct AsServed;

impl Reach for AsServed {
    fn far(role: &PlanRole) -> Merging {
        picture_merging(role)
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
}

/// It as a server takes it.
pub type GemmaWithPictures = Merged<PicturesInRanks, AsServed>;

/// Planted: the two plans of each step in each other's place ([`GreedyFirst`]).
pub struct PicturesGreedyFirst;

impl Reach for PicturesGreedyFirst {
    fn far(role: &PlanRole) -> Merging {
        AsServed::far(role)
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
    fn in_order(plans: Plans) -> Plans {
        GreedyFirst::in_order(plans)
    }
}

/// It with that fault.
pub type GreedyPlansFirst = Merged<PicturesInRanks, PicturesGreedyFirst>;

impl InRanks for PicturesInRanks {
    const MERGED: &'static str = "tpu-sim-gemma-pictures";
    fn merged() -> &'static OnceLock<Vec<Emitted>> {
        &MERGED
    }
    fn whole() -> &'static OnceLock<Vec<Emitted>> {
        &STEPS
    }
}

/// The plans whose heads are not those of `other`.
fn plans_without(
    other: HeadChoice,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let cut = Parallelism::of(&[PicturesInRanks::RANKS], &HALVES_WITH_PICTURES).on_whole_arrays();
    let reads = ranks::catalog(&[WITH, OF_EVERY_STEP], STEPS_WITH_PICTURE);
    let encoder = AuxInputKernels {
        makes: (&ranks::catalog(&[ENCODER], &[ONE_PICTURE]), &[ONE_PICTURE]),
        rows: None,
        reads: (&catalog_without(&reads, other), STEPS_WITH_PICTURE),
    };
    let (serves, kept) = (catalog_without(catalog, other), StepsKept::ONE_STEP);
    let made = plans_on_gpus_with_aux_inputs(model, &cut, &serves, at, kept, &encoder);
    let mut plans = made.map_err(|e| format!("plan builder: {e:?}"))?;
    let mut roles = plans.plans.iter().map(|p| &p.role);
    let encoder = roles.position(|r| *r == PlanRole::Value(ONE_PICTURE));
    let encoder = encoder.ok_or("no plan of the encoder")?;
    let kept = ["all_picture_projections", "all_picture_projections_kept"];
    point_at_the_one_place(&mut plans, encoder, kept, &declared)?;
    Ok(plans)
}

impl SmallModel for PicturesInRanks {
    type Kernels = MadeUp<PicturesAnswer>;

    const NAME: &'static str = "tpu-sim-gemma-pictures-apart";
    const PROGRAMS: &'static [&'static [&'static Binary]] = &PROGRAMS;
    const PAGES: u64 = STORES[0] as u64;
    const WINDOW: Option<(u64, u32)> = Some((STORES[1] as u64, WINDOW_KEPT[0]));
    const PAGE_ROWS: u64 = PAGE as u64;
    const SLOTS: u64 = MAX_SLOTS as u64;
    const STATES: Option<u64> = None;
    const RANKS: usize = CHIPS as usize;

    fn served() -> Application {
        coral_gemma3_tpu::tpu_gemma3_pictures()
    }

    fn config() -> &'static str {
        static CONFIG: LazyLock<String> = LazyLock::new(model::pictures::config);
        &CONFIG
    }

    fn family() -> &'static dyn TokenFamily {
        &Gemma3Pictures
    }

    fn model() -> TokenModel {
        let source = read_config(Self::config().as_bytes()).unwrap_or_else(|e| panic!("{e:?}"));
        Gemma3Pictures
            .read(source)
            .unwrap_or_else(|e| panic!("{e:?}"))
    }

    fn catalog() -> KernelCatalogWire {
        ranks::catalog(&[WITHOUT, OF_EVERY_STEP], SIZES)
    }

    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        // Each plan of steps has a greedy twin, as the target has them; the encoder is there once.
        let of = |other| plans_without(other, model, catalog, at);
        with_twins(of(HeadChoice::Greedy)?, of(HeadChoice::Sampled)?)
    }

    fn checkpoint() -> Vec<u8> {
        file_of(model::pictures::weights_with_pictures())
    }

    fn files() -> Vec<(&'static str, Vec<u8>)> {
        crate::pictures::text_files()
    }

    fn arrays(b: &Binary) -> Vec<ProgramArrayWire> {
        let of = if b.entry.starts_with("all8_picture_") {
            array_of_the_encoder
        } else {
            array_of
        };
        b.params.iter().map(|p| of(b, p)).collect()
    }

    fn stores() -> Vec<KeptStore> {
        let picture = KeptStore {
            of: ArrayType {
                element: Element::U16,
                dims: vec![model::pictures::ROWS as u64, 64],
            },
            entry_dims: 1,
            dealt: false,
            first_is_nobodys: false,
        };
        let pages = GemmaInRanks::stores().into_iter();
        pages.chain([picture]).collect()
    }

    fn emitted() -> &'static OnceLock<Vec<Emitted>> {
        &EMITTED
    }

    fn calls() -> PinnedCalls {
        GemmaInRanks::calls()
    }

    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
        use model::pictures::{small, Part, Sees};
        static BOTH: LazyLock<[model::WordProgram; 2]> =
            LazyLock::new(|| [false, true].map(|r| small(r, Sees::AsPublished)));
        let prompt: Vec<Part> = prompt.iter().map(|w| Part::Word(*w)).collect();
        BOTH[usize::from(rounds)].told_with(&prompt, &[], n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::against;

    /// Every row gives an entry, and each entry its contract.
    #[test]
    fn every_row_is_offered() {
        for (rows, sizes) in [
            (&[WITHOUT, OF_EVERY_STEP][..], SIZES),
            (&[WITH, OF_EVERY_STEP][..], STEPS_WITH_PICTURE),
            (&[ENCODER][..], &[ONE_PICTURE][..]),
        ] {
            assert_eq!(ranks::faults(rows, sizes), Vec::<String>::new());
            let catalog = ranks::catalog(rows, sizes);
            let listed: usize = rows.iter().map(|r| r.len()).sum();
            assert_eq!((catalog.entries.len(), rows.is_empty()), (listed, false));
            assert_eq!(catalog.unmade(), vec![]);
        }
    }

    /// The served table has none of these programs.
    #[test]
    fn the_served_table_has_none_of_these_programs() {
        against::served_has_none(&PROGRAMS);
    }
}
