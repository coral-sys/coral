//! **DeepSeek-V4-Flash on four H100s with draft tokens from its own drafter**: up to six after
//! each request's last token, which the next step verifies, and behind them up to five from the
//! request's own text where a step has room. A client gets the tokens that the model
//! itself gives: a rejected draft token is discarded. Three things differ from the target without
//! drafts: the number of steps in the model's token rule, the step sizes, and the plans of the
//! drafter's passes that run behind them. `coral serve` serves this target, and not the one without
//! draft tokens.
use crate::{catalog_for, own_rows, size, GPUS, H100_DEEPSEEK4, LARGEST, MODEL};
use crate::LINES;
use coral_model_deepseek4::DeepSeek4;
use coral_planner_lm::plan::halves::{plans_on_gpus_with_drafter, with_parts_for, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::{DrafterSpec, Plans};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::kernel::{KernelCatalogWire, KernelEntryWire, PartPatternWire, BatchBucketWire};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{with_more_steps, MadeTable, Proposer, TokenFamily, TokenModel};
use coral_server_startup::{AcceptancePrior, Application, BootConfig, Measured, WorldConfig};
use std::num::NonZeroU64;

/// The most draft tokens after a request's last token: the number that the drafter makes in one
/// block here. The checkpoint's own number is five. Each row of a block reads the whole block, so a
/// longer one is asked of the same weights.
const DRAFTS: NonZeroU64 = NonZeroU64::MIN.saturating_add(5);

/// The most draft tokens of a request in one step, whoever found them: the drafter's, and behind
/// them those with which the request's own text went on where it stood before. A step of 7 rows has
/// room for the drafter's alone, and one of 12 for all of one request's.
const JUDGED: u64 = DRAFTS.get() + 5;

/// The step sizes: up to 1, 8 and 32 requests, each with its last token and six draft tokens, and
/// larger ones for pieces of prompts beside them. vLLM captures its graphs for the same sizes. A
/// piece of up to 192 rows goes in the size of 32 requests. One request has a size more, for the
/// tokens of its own text behind the drafter's: in the step of 48 rows they would cost it some 3
/// ms.
pub const CLASSES: [BatchBucketWire; 8] = [
    size(1, 7),
    size(1, 1 + JUDGED),
    size(8, 48),
    size(32, 192),
    size(32, 512),
    size(32, 1_024),
    size(32, 2_048),
    size(32, LARGEST as u64),
];

/// The sizes of the drafter's passes behind these steps, beside the steps' own: over a block of six
/// rows, one for each draft token, and one row a request for each of the drafts in turn. The blocks
/// of eight and of 32 requests have the size of the steps of 48 and of 192 rows.
pub(crate) const PASSES: [BatchBucketWire; 4] =
    [size(1, 1), size(1, BLOCK), size(8, 8), size(32, 32)];

/// The rows of a request in a pass over a block: one for each draft token.
pub const BLOCK: u64 = DRAFTS.get();

/// How many passes of the drafter run behind a step of each of [`CLASSES`]: one that keeps what the
/// drafter needs of each row, one over a block of six rows, and one for each of the six drafts,
/// which are made one after the other. They also run behind steps with prompts, for the requests to
/// which the step gave a token: otherwise a server that always has prompts to read would draft for
/// nobody.
const DRAFT_PASSES: [u64; CLASSES.len()] = [2 + DRAFTS.get(); CLASSES.len()];

/// For each of [`CLASSES`], whether there is also a plan of the first pass alone. It runs behind a
/// step after which nobody wants a draft token, as when all its prompts go on, so that what the
/// drafter keeps has no gap.
const ALONE: [bool; CLASSES.len()] = [true; CLASSES.len()];

/// **The model as a server on `cards` cards reads it when it drafts tokens**: with the drafter's
/// tensors and the values that the drafter starts from, with each card's part of those tensors
/// where the drafter is split, and with up to `JUDGED` draft tokens a record (a submitted batch) in
/// its token rule.
pub struct ModelAndDrafter {
    /// The model without its drafter.
    pub model: DeepSeek4,
    /// The number of cards.
    pub cards: u64,
}

impl ModelAndDrafter {
    /// Reads the model and its drafter.
    ///
    /// # Errors
    /// What [`DeepSeek4::read_with_drafter`] refuses, and a drafter that cannot be split over these
    /// cards.
    pub fn both(&self, source: &ConfigReader) -> Result<(TokenModel, Proposer), ModelError> {
        let (model, network) = self.model.read_with_drafter(source, Some(DRAFTS))?;
        let shared = with_parts_for(model, &network, LINES, self.cards);
        let mut model = shared.map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))?;
        model.reference = with_more_steps(model.reference, JUDGED)
            .map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))?;
        Ok((model, network))
    }
}

impl ModelSpec for ModelAndDrafter {
    fn name(&self) -> &'static str {
        self.model.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.model.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let (m, _) = self.both(config)?;
        // Marks the settings that the model reads as read.
        self.model.reference(config)?;
        Ok(m.reference)
    }
}

impl TokenFamily for ModelAndDrafter {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        Ok(self.both(&source)?.0)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.model.tables(source)
    }
}

/// The model with its drafter on this target's cards. It takes texts as long as the server without
/// the drafter does: both have the number of pages for which the index's kernels are made.
const BOTH: ModelAndDrafter = ModelAndDrafter {
    model: MODEL,
    cards: GPUS as u64,
};

/// What makes the query of a row and keeps the row, in a step of the model and in a block of the
/// drafter.
const MODEL_ROWS: &str = "coral.h100/query_and_kept_row";
const BLOCK_ROWS: &str = "coral.h100/query_and_block";

fn catalog() -> KernelCatalogWire {
    catalog_for(&CLASSES, &PASSES)
}

/// The model's plans, and behind each class those of the drafter's passes, split over the cards by
/// the model's own lines. One catalog has the kernels of both.
///
/// # Errors
/// The builder's own word.
pub fn plans_with_drafter(
    source: ConfigReader,
    m: &TokenModel,
    kernels: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let (_, network) = BOTH
        .both(&source)
        .map_err(|e| format!("the drafter: {e:?}"))?;
    let kept = StepsKept {
        width: NonZeroU64::MIN.saturating_add(JUDGED),
        fresh: None,
    };
    // The drafter's own choices are the first card's, which it sends: a wrong draft token costs no
    // token, so nobody compares them.
    let of_one = |e: &&KernelEntryWire| {
        !e.covers
            .parts
            .iter()
            .any(|p| matches!(p, PartPatternWire::AllRanks { .. }))
    };
    // A step of 48 or 192 rows is one of the model or eight or 32 blocks of the drafter, and each
    // has a kernel of its own for its rows. So each side is given its own alone.
    let without = |id: &str| KernelCatalogWire {
        entries: kernels
            .entries
            .iter()
            .filter(|e| e.id != id)
            .cloned()
            .collect(),
        ..kernels.clone()
    };
    let of_model = without(BLOCK_ROWS);
    let mut of_drafter = without(MODEL_ROWS);
    of_drafter.entries.retain(|e| of_one(&e));
    let with_drafter = DrafterSpec {
        network: &network,
        kernels: &of_drafter,
        passes_after: &DRAFT_PASSES,
        alone: &ALONE,
        // Its first part only keeps by itself.
        keeps_first: &[],
    };
    let own_rows = own_rows(m);
    plans_on_gpus_with_drafter(
        m,
        &Parallelism::of(&[GPUS], LINES).by_rows(&own_rows),
        &of_model,
        at,
        kept,
        with_drafter,
    )
    .map(super::packed)
    .map_err(|e| format!("plan builder: {e:?}"))
}

/// **The served target.** Behind the last record of an answer a pass of the drafter goes only if
/// that record filled a page that other requests may find. Only full pages are shared, so a chat
/// that goes on finds the drafter's own rows in them.
pub const H100_DEEPSEEK4_DRAFTS: Application = Application {
    name: "h100-deepseek4-drafts",
    model: &BOTH,
    catalog,
    plans: |source, m, kernels, at, copies| {
        plans_with_drafter(source, m, kernels, at)?.planned(copies)
    },
    stand_ins: &[],
    config: BootConfig {
        // Fewer than [`H100_DEEPSEEK4`] has: a replay of long chats gave as many tokens a second
        // with 64 as with 128. The plans of all 43 layers are 8.2 GB under V4's limit with 64.
        world: WorldConfig {
            window_kept_pages: Some(64),
            ..H100_DEEPSEEK4.config.world
        },
        ..H100_DEEPSEEK4.config
    },
    measured: Measured {
        draft_prior: Some(&DRAFT_PRIOR),
        // Steps of 7, 12 and 48 rows were 0.8 ms quicker so on four H100s, in one start of a trial.
        // No larger step was tried.
        side_by_side_tokens: 48,
        ..H100_DEEPSEEK4.measured
    },
    ..H100_DEEPSEEK4
};

/// How often draft tokens were accepted: **counted on 58 answers of 14 recorded coding sessions**,
/// without a server, with prompts of up to 40,000 tokens. The drafter's six over all places; the
/// text's over the 5,638 places where all six stood, of which 3,974 had an earlier match. The
/// single match lengths have 137 to 1,697 places each and jump, so two lines stand for all: up to
/// 11 tokens and from 12 on. It counts as 50 submitted draft tokens at each place, as Llama's
/// target has it: that number was not measured with this model.
const DRAFT_PRIOR: AcceptancePrior = {
    const SHORT: [f64; 5] = [0.91, 0.81, 0.71, 0.61, 0.54];
    const LONG: [f64; 5] = [0.96, 0.92, 0.88, 0.85, 0.82];
    AcceptancePrior {
        drafter: &[0.973, 0.933, 0.886, 0.822, 0.756, 0.643],
        rates: [SHORT, SHORT, SHORT, SHORT, SHORT, SHORT, LONG, LONG, LONG],
        submitted: 50.0,
    }
};
const _: () = assert!(DRAFT_PRIOR.drafter.len() as u64 == DRAFTS.get());

const _: () = assert!(H100_DEEPSEEK4_DRAFTS
    .config
    .right_for(&H100_DEEPSEEK4_DRAFTS.card));
