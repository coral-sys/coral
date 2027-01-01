//! **The small Llama as eight v6e chips are to serve it** ([`TwinInRanks`]): tables of 256 requests
//! and page lists much longer than a request needs, both at once. The model, files and words are
//! those of [`super::LlamaInRanks`]. A page has 2 positions and a list 256 pages, so a request of
//! 130 positions has pages past the 64th of its list. A step in which every row is a request's one
//! token is one program ([`TwinWhole`]). Every step can take its tokens from the picks of the step
//! before, which chip 0 keeps. Each size has two plans: one that samples, and one that takes the
//! largest logit alone, for steps in which nobody draws.
use super::contracts::*;
use super::table::{by_pages, by_rows};
use super::{array_on, pool_of, LlamaInRanks};
use crate::merged::{FewSaidMany, ManyToFew, AnswersWhole, GreedyFirst, InRanks, Merged};
use crate::model::WordsTold;
use crate::small::{Fed, KeptStore, SmallModel};
use crate::table::{kernel, Row};
use crate::texts::{self, plans_cut, Emitted};
use coral_model_llama31::tp2::HALVES;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::halves::Parallelism;
use coral_kernel_tpu::binaries::program;
use coral_kernel_tpu::binaries::ranks::slots;
use coral_kernel_tpu::catalog::offer::{ranks, OfferedRow, RowNumbers, RowSizes};
use coral_kernel_tpu::catalog::{catalog_without, HeadChoice};
use coral_kernel_tpu::offered;
use coral_kernel_tpu::pools::{paired, PairedKv};
use coral_lowering_stablehlo::calls::{plain_on, Generation, PinnedCalls};
use coral_made_up::{MadeUp, MadeUpAnswer, Question};
use coral_plan_contract_builders::card::of_card;
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::declared::CardKernel;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::program::ProgramArrayWire;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::{with_twins, Plans};
use coral_server_startup::Application;
use std::sync::OnceLock;

/// The most requests that a table holds.
pub const MAX_SLOTS: usize = 256;
/// Positions of a page.
pub const PAGE: usize = 2;
/// The positions that a list has pages for: 256 pages, twice what the longest request takes, since
/// the model has 256 positions.
pub const MAX_LEN: usize = 512;
/// The picks that chip 0 keeps from step to step, at every step size.
pub const KEPT: usize = MAX_SLOTS;
/// The pages of the pool: 16 positions for each request that a table holds.
pub const MOST_PAGES: usize = 2048;

const fn size(requests: u64, tokens: u64) -> BatchBucketWire {
    BatchBucketWire { requests, tokens }
}

/// The most requests of the steps with prompts that are there again for few of them.
pub const FEW: usize = 32;

/// The step sizes: a row of each of up to 32, 64, 128 or 256 requests, and up to 512,
/// 1,024 and 2,048 rows of answers and prompts. The last three are those with prompts again, for at
/// most [`FEW`] requests.
pub const SIZES: &[BatchBucketWire] = &[
    size(32, 32),
    size(64, 64),
    size(128, 128),
    size(256, 256),
    size(256, 512),
    size(256, 1024),
    size(256, 2048),
    size(FEW as u64, 512),
    size(FEW as u64, 1024),
    size(FEW as u64, 2048),
];

/// The part of [`SIZES`] in front of those for few requests, and those.
pub const SIZES_OF_MANY: &[BatchBucketWire] = SIZES.split_at(7).0;
/// See [`SIZES_OF_MANY`].
pub const SIZES_OF_FEW: &[BatchBucketWire] = SIZES.split_at(7).1;

/// A rank's pool of a layer.
pub const POOL: PairedKv = paired(4, 1, 4, PAGE, MAX_LEN, MAX_SLOTS);

/// The programs of one operator, one for each number of rows of [`SIZES`].
macro_rules! programs {
    ($(#[$doc:meta])* $list:ident, $params:ident, $stem:literal, $consts:tt) => {
        $(#[$doc])*
        pub const $list: &[&Binary] = &[
            programs!(@one $params, $stem, $consts, 32),
            programs!(@one $params, $stem, $consts, 64),
            programs!(@one $params, $stem, $consts, 128),
            programs!(@one $params, $stem, $consts, 256),
            programs!(@one $params, $stem, $consts, 512),
            programs!(@one $params, $stem, $consts, 1024),
            programs!(@one $params, $stem, $consts, 2048),
        ];
    };
    (@one $params:ident, $stem:literal, [$($sized:tt),*], $rows:literal) => {
        &program(
            concat!($stem, "_r", $rows, "_bf16"),
            &[("ROWS", $rows), $($sized),*],
            slots::$params,
        )
    };
}

/// The attention of a step of so many requests and rows.
macro_rules! attend {
    ($stem:literal, $requests:literal, $rows:literal) => {
        &program(
            concat!(
                $stem,
                "_h4_g1_d4_c2_p2048_m256_r",
                $rows,
                "_q",
                $requests,
                "_bf16"
            ),
            &[
                ("ROWS", $rows),
                ("HEADS", 4),
                ("KV_HEADS", 1),
                ("HEAD", 4),
                ("PAGE", 2),
                ("PAGES", 2048),
                ("TABLE_ROW", 256),
                ("REQUESTS", $requests),
            ],
            slots::ATTEND,
        )
    };
}

/// The head of a step in which each row gives a token, by its name.
macro_rules! head {
    ($stem:literal, $rows:literal) => {
        &program(
            concat!("all8_heads_", $stem, "_k128_n6_r", $rows, "_bf16"),
            &[("ROWS", $rows), ("K", 128), ("N", 6)],
            slots::HEAD_ONCE,
        )
    };
}

/// The head over the rows that give a token, out of so many, by its name.
macro_rules! picked_head {
    ($stem:literal, $of:literal, $rows:literal) => {
        &program(
            concat!(
                "all8_picked_heads_",
                $stem,
                "_k128_n6_of",
                $of,
                "_r",
                $rows,
                "_bf16"
            ),
            &[("ROWS", $rows), ("K", 128), ("N", 6), ("OF_ROWS", $of)],
            slots::PICKED_HEAD_ONCE,
        )
    };
}

programs!(
    /// The token of each row: the host's, or a pick of the step before.
    FEED,
    FEED_ONCE,
    "all8_feed_v48_k256",
    [("VOCAB", 48), ("KEPT", 256)]
);
programs!(
    /// The embedding of the token that each rank has.
    EMBED,
    EMBED_FED,
    "all8_embed_fed_v48_w128",
    [("VOCAB", 48), ("WIDTH", 128)]
);
programs!(
    /// The angles.
    ANGLES,
    ANGLES,
    "all8_angles_t256_h2",
    [("TABLE_ROWS", 256), ("HALF", 2)]
);
programs!(
    /// The norm.
    NORM,
    NORM,
    "all8_norm_w128",
    [("WIDTH", 128), ("EPS_NUM", 1), ("EPS_DEN", 100000)]
);
programs!(
    /// The sum.
    ADD,
    ADD,
    "all8_add_w128",
    [("WIDTH", 128)]
);
programs!(
    /// The queries.
    PRODUCT_16,
    PRODUCT,
    "all8_product_k128_n16",
    [("K", 128), ("N", 16)]
);
programs!(
    /// The keys, and the values.
    PRODUCT_4,
    PRODUCT,
    "all8_product_k128_n4",
    [("K", 128), ("N", 4)]
);
programs!(
    /// The gate, and what it gates.
    PRODUCT_12,
    PRODUCT,
    "all8_product_k128_n12",
    [("K", 128), ("N", 12)]
);
programs!(
    /// The outputs of the attention.
    SUMMED_16,
    PRODUCT,
    "all8_products_summed_k16_n128",
    [("K", 16), ("N", 128)]
);
programs!(
    /// The last product of the MLP.
    SUMMED_12,
    PRODUCT,
    "all8_products_summed_k12_n128",
    [("K", 12), ("N", 128)]
);
programs!(
    /// The turn of the queries.
    TURN_4,
    TURN,
    "all8_turn_h4_d4",
    [("HEADS", 4), ("HEAD", 4)]
);
programs!(
    /// The turn of the keys.
    TURN_1,
    TURN,
    "all8_turn_h1_d4",
    [("HEADS", 1), ("HEAD", 4)]
);
programs!(
    /// The activation.
    GATE,
    GATE,
    "all8_gate_w12",
    [("WIDTH", 12)]
);
programs!(
    /// The store of keys and values.
    KEEP,
    KEEP,
    "all8_keep_g1_d4_c2_p2048",
    [("KV_HEADS", 1), ("HEAD", 4), ("PAGE", 2), ("PAGES", 2048)]
);

/// The attention, at each of [`SIZES_OF_MANY`]. The page table that it is given has a row for each
/// request of the step, 32 to 256, and the buffer under it has 256 of them.
pub const ATTEND: &[&Binary] = &[
    attend!("all8_attend", 32, 32),
    attend!("all8_attend", 64, 64),
    attend!("all8_attend", 128, 128),
    attend!("all8_attend", 256, 256),
    attend!("all8_attend", 256, 512),
    attend!("all8_attend", 256, 1024),
    attend!("all8_attend", 256, 2048),
];

/// The same at each of [`SIZES_OF_FEW`].
pub const ATTEND_OF_FEW: &[&Binary] = &[
    attend!("all8_attend_of_few", 32, 512),
    attend!("all8_attend_of_few", 32, 1024),
    attend!("all8_attend_of_few", 32, 2048),
];

/// The head with the sampler.
pub const HEAD_6: &[&Binary] = &[
    head!("once", 32),
    head!("once", 64),
    head!("once", 128),
    head!("once", 256),
];

/// The same over the rows that give a token.
pub const PICKED_HEAD_6: &[&Binary] = &[
    picked_head!("once", 512, 32),
    picked_head!("once", 512, 256),
];

/// The same of 1,024 rows.
pub const PICKED_HEAD_6_OF_1024: &[&Binary] = &[
    picked_head!("once", 1024, 32),
    picked_head!("once", 1024, 256),
];

/// The same of the rows of the largest step.
pub const PICKED_HEAD_6_OF_2048: &[&Binary] = &[
    picked_head!("once", 2048, 32),
    picked_head!("once", 2048, 256),
];

/// The head that takes the largest logit, for steps in which nobody draws.
pub const GREEDY_6: &[&Binary] = &[
    head!("greedy", 32),
    head!("greedy", 64),
    head!("greedy", 128),
    head!("greedy", 256),
];

/// The same over the rows that give a token.
pub const PICKED_GREEDY_6: &[&Binary] = &[
    picked_head!("greedy", 512, 32),
    picked_head!("greedy", 512, 256),
];

/// The same of 1,024 rows.
pub const PICKED_GREEDY_6_OF_1024: &[&Binary] = &[
    picked_head!("greedy", 1024, 32),
    picked_head!("greedy", 1024, 256),
];

/// The same of the rows of the largest step.
pub const PICKED_GREEDY_6_OF_2048: &[&Binary] = &[
    picked_head!("greedy", 2048, 32),
    picked_head!("greedy", 2048, 256),
];

/// Every program.
pub const PROGRAMS: &[&[&Binary]] = &[
    FEED,
    EMBED,
    ANGLES,
    NORM,
    ADD,
    PRODUCT_16,
    PRODUCT_4,
    PRODUCT_12,
    SUMMED_16,
    SUMMED_12,
    HEAD_6,
    TURN_4,
    TURN_1,
    GATE,
    KEEP,
    ATTEND,
    ATTEND_OF_FEW,
    PICKED_HEAD_6,
    PICKED_HEAD_6_OF_1024,
    PICKED_HEAD_6_OF_2048,
    GREEDY_6,
    PICKED_GREEDY_6,
    PICKED_GREEDY_6_OF_1024,
    PICKED_GREEDY_6_OF_2048,
];

const ROWS: i64 = 2048;
const REQUESTS: i64 = MAX_SLOTS as i64;
const PAGES: i64 = MOST_PAGES as i64;

/// The contracts, sorted by name, each with the most of each size.
const KERNELS: &[CardKernel] = &[
    kernel(&all_adds::TEXT, &[ROWS]),
    kernel(&all_angles::TEXT, &[ROWS]),
    kernel(&all_attend::TEXT, &[ROWS, REQUESTS, PAGES]),
    kernel(&all_embeds_fed::TEXT, &[ROWS]),
    kernel(&all_feeds_once::TEXT, &[ROWS, KEPT as i64]),
    kernel(&all_gate::TEXT, &[ROWS]),
    kernel(&all_heads_greedy::TEXT, &[REQUESTS]),
    kernel(&all_heads_once::TEXT, &[REQUESTS]),
    kernel(&all_keep::TEXT, &[ROWS, REQUESTS, PAGES]),
    kernel(&all_norms::TEXT, &[ROWS]),
    kernel(&all_picked_heads_greedy::TEXT, &[REQUESTS, ROWS]),
    kernel(&all_picked_heads_once::TEXT, &[REQUESTS, ROWS]),
    kernel(&all_products::TEXT, &[ROWS]),
    kernel(&all_products_summed::TEXT, &[ROWS]),
    kernel(&all_turn::TEXT, &[ROWS]),
];

fn digest_of(name: &str) -> Option<[u8; 32]> {
    texts::digest_in::<TwinInRanks>(name)
}

/// What a startup asks of this table.
pub struct TwinAnswer(Question);

impl From<Question> for TwinAnswer {
    fn from(question: Question) -> Self {
        TwinAnswer(question)
    }
}

impl From<TwinAnswer> for MadeUpAnswer {
    fn from(TwinAnswer(q): TwinAnswer) -> Self {
        let found = of_card(KERNELS, digest_of, &q.name, q.variant, &q.args);
        MadeUpAnswer {
            target: "tpu:v5e",
            kernel: found.and_then(kernel_of),
        }
    }
}

fn picked_row(n: RowNumbers<'_, '_>, row: usize) -> Row<all_picked_heads_once::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_once::variant(row, picked, picks, live, rows)
}

fn picked_greedy_row(n: RowNumbers<'_, '_>, row: usize) -> Row<all_picked_heads_greedy::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_greedy::variant(row, picked, picks, live, rows)
}

fn greedy_row(n: RowNumbers<'_, '_>) -> Row<all_heads_greedy::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_greedy::variant(0, live, rows)
}

fn feed_row(n: RowNumbers<'_, '_>) -> Row<all_feeds_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_feeds_once::variant(0, live, rows, n.param("prev")?, KEPT)
}

fn head_row(n: RowNumbers<'_, '_>) -> Row<all_heads_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_once::variant(0, live, rows)
}

fn attend_row(n: RowNumbers<'_, '_>, row: usize) -> Row<all_attend::Variant> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    all_attend::variant(row, live, rows, requests, reqs, pages, MOST_PAGES, slots)
}

/// The rows that a plan builder is offered.
const OFFERED: &[OfferedRow] = &[
    offered!(digest_of, RowSizes::Any, |n| feed_row(n)),
    by_rows!(digest_of, all_embeds_fed, 0),
    by_rows!(digest_of, all_angles, 1),
    by_rows!(digest_of, all_norms, 1),
    by_rows!(digest_of, all_adds, 1),
    by_rows!(digest_of, all_products, 3),
    by_rows!(digest_of, all_products, 4),
    by_rows!(digest_of, all_products, 5),
    by_rows!(digest_of, all_products_summed, 2),
    by_rows!(digest_of, all_products_summed, 3),
    offered!(digest_of, RowSizes::OneRowEach, |n| head_row(n)),
    offered!(digest_of, RowSizes::SeveralOf(512), |n| picked_row(n, 0)),
    offered!(digest_of, RowSizes::SeveralOf(1024), |n| picked_row(n, 1)),
    offered!(digest_of, RowSizes::SeveralOf(2048), |n| picked_row(n, 2)),
    offered!(digest_of, RowSizes::OneRowEach, |n| greedy_row(n)),
    offered!(digest_of, RowSizes::SeveralOf(512), |n| picked_greedy_row(
        n, 0
    )),
    offered!(digest_of, RowSizes::SeveralOf(1024), |n| picked_greedy_row(
        n, 1
    )),
    offered!(digest_of, RowSizes::SeveralOf(2048), |n| picked_greedy_row(
        n, 2
    )),
    by_rows!(digest_of, all_turn, 2),
    by_rows!(digest_of, all_turn, 3),
    by_rows!(digest_of, all_gate, 1),
    by_pages!(digest_of, all_keep, 1, MOST_PAGES),
    offered!(digest_of, RowSizes::Among(SIZES_OF_MANY), |n| attend_row(
        n, 1
    )),
    offered!(digest_of, RowSizes::Among(SIZES_OF_FEW), |n| attend_row(
        n, 2
    )),
];

/// The small Llama over eight ranks with tables of 256 requests and lists of 256 pages.
pub struct TwinInRanks;

static EMITTED: OnceLock<Vec<Emitted>> = OnceLock::new();
static MERGED: OnceLock<Vec<Emitted>> = OnceLock::new();
static WHOLE: OnceLock<Vec<Emitted>> = OnceLock::new();

/// It as a server takes it: one program for a step in which every row is a request's one token.
pub type TwinWhole = Merged<TwinInRanks, AnswersWhole>;

/// Planted: the same with the greedy plan of each size where the one that samples belongs.
pub type TwinGreedyFirst = Merged<TwinInRanks, GreedyFirst>;

/// Planted: the same whose plans with prompts for few requests are said to take many.
pub type TwinFewSaidMany = Merged<TwinInRanks, FewSaidMany>;

/// Planted: the same said behind the planner's check.
pub type TwinManyToFew = Merged<TwinInRanks, ManyToFew>;

impl InRanks for TwinInRanks {
    const MERGED: &'static str = "tpu-sim-twin-merged";
    fn merged() -> &'static OnceLock<Vec<Emitted>> {
        &MERGED
    }
    fn whole() -> &'static OnceLock<Vec<Emitted>> {
        &WHOLE
    }
}

impl SmallModel for TwinInRanks {
    type Kernels = MadeUp<TwinAnswer>;

    const NAME: &'static str = "tpu-sim-twin";
    const PROGRAMS: &'static [&'static [&'static Binary]] = PROGRAMS;
    const PAGES: u64 = MOST_PAGES as u64;
    const PAGE_ROWS: u64 = PAGE as u64;
    const SLOTS: u64 = MAX_SLOTS as u64;
    const STATES: Option<u64> = None;
    const RANKS: usize = LlamaInRanks::RANKS;

    fn served() -> Application {
        coral_llama31_tpu::tpu_v6e()
    }

    fn config() -> &'static str {
        LlamaInRanks::config()
    }

    fn family() -> &'static dyn TokenFamily {
        &Fed(Llama31)
    }

    fn model() -> TokenModel {
        LlamaInRanks::model().fed().expect("a model with the edge")
    }

    fn catalog() -> KernelCatalogWire {
        ranks::catalog(&[OFFERED], SIZES)
    }

    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        // The first rank alone chooses the tokens, by the program of all. A size has a plan of each
        // of the two heads, as the served target has.
        let cut = Parallelism::of(&[Self::RANKS], &HALVES).on_one_device(&[], &[]);
        let of = |other| plans_cut(&cut, model, &catalog_without(catalog, other), at);
        with_twins(of(HeadChoice::Greedy)?, of(HeadChoice::Sampled)?)
    }

    fn checkpoint() -> Vec<u8> {
        LlamaInRanks::checkpoint()
    }

    fn arrays(b: &Binary) -> Vec<ProgramArrayWire> {
        // A step's table has as many rows as the step has requests.
        let own = b.consts.iter().find(|c| c.0 == "REQUESTS");
        let rows = own.map_or(MAX_SLOTS, |c| c.1);
        b.params.iter().map(|p| array_on(b, p, rows)).collect()
    }

    /// Plain operations, since no kernel of a v6e server has the small shapes, in the form for
    /// those chips: the store promises that no slot comes twice.
    fn calls() -> PinnedCalls {
        plain_on(Generation::V6e)
    }

    fn stores() -> Vec<KeptStore> {
        pool_of(Self::PAGES, Self::PAGE_ROWS)
    }

    fn emitted() -> &'static OnceLock<Vec<Emitted>> {
        &EMITTED
    }

    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
        LlamaInRanks::told(rounds, prompt, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::against;
    use coral_plan_schema::program::ElementWire;

    /// Every row gives an entry, and each entry its contract.
    #[test]
    fn every_row_is_offered() {
        assert_eq!(ranks::faults(&[OFFERED], SIZES), Vec::<String>::new());
        let catalog = TwinInRanks::catalog();
        assert_eq!(
            (catalog.entries.len(), OFFERED.is_empty()),
            (OFFERED.len(), false)
        );
        assert_eq!(catalog.unmade(), vec![]);
    }

    /// Each contract launches its program with the operands of the served one.
    #[test]
    fn the_operands_are_those_of_the_served_contracts() {
        against::operands_are_served(KERNELS, &[256, 512, 1024, 2048]);
    }

    /// **The table of a step is as long as the step has requests**, and shorter than its buffer in
    /// the steps of fewer than 256.
    #[test]
    fn a_table_has_a_row_for_each_request_of_its_step() {
        let long = ATTEND
            .iter()
            .chain(ATTEND_OF_FEW)
            .flat_map(|b| TwinInRanks::arrays(b));
        let long = long.filter(|a| a.element == ElementWire::I32 && a.shape.len() == 2);
        let long: Vec<u64> = long.map(|a| a.shape[0]).collect();
        let of: Vec<u64> = SIZES.iter().map(|s| s.requests).collect();
        assert_eq!(long, of);
        assert_eq!(of, [32, 64, 128, 256, 256, 256, 256, 32, 32, 32]);
    }
}
