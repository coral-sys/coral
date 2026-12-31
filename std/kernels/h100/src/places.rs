//! **Where the H100's contracts stand in a plan**: one constant a place, the steps and the part of
//! the operations that a contract's row names in `on: ..`. A place says at which steps a kernel is
//! right ([`EntrySteps`]) and takes from the application the step sizes, and of several kernels
//! that are right at one the one that runs ([`KernelChoice`]).
use crate::binaries::code::{FA3_PREPARE_VARLEN_W1, FA3_PREPARE_VARLEN_W2};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::kernel::NO_BUILD;
use coral_plan_schema::contract_entry::{AxisWire, PartPatternWire, BatchBucketWire};
use coral_plan_schema::family::{
    BuildTokens, BatchBucketRange, KernelChoice, KernelFamily, KernelApplicability, Runs,
};
use crate::picks::LT_DSV2_MLA_UK;

/// A step size: the most requests in a record, `rows`, and the most batch tokens over all of them,
/// `steps`.
#[must_use]
pub const fn class(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// The most requests of a step, so the most picks that it keeps for the next one: a contract that
/// reads them has room for so many.
pub const KEPT_PICKS: usize = 32;

/// **At which steps an entry may stand, and for which part of its operations.** It names no step
/// size: an application gives its own.
#[derive(Clone, Copy, Debug)]
pub struct EntrySteps {
    steps: Steps,
    part: PartPatternWire,
}

#[derive(Clone, Copy, Debug)]
enum Steps {
    /// Those of a rule.
    Of(BatchBucketRange),
    /// Those with more rows than requests, so with a table of the rows that give a token.
    Mixed,
    /// Those with so many rows a request, one of these numbers.
    Each([u64; 2]),
    /// Those at which the kernel of this name runs, by the application's choice among these.
    Kernel(&'static [KernelApplicability], &'static str),
}

impl EntrySteps {
    /// The steps of `rule` with up to [`KEPT_PICKS`] requests.
    pub const fn of(rule: BatchBucketRange, part: PartPatternWire) -> EntrySteps {
        EntrySteps {
            steps: Steps::Of(rule),
            part,
        }
    }

    /// The steps with more rows than requests, of up to [`KEPT_PICKS`] requests.
    const fn mixed(part: PartPatternWire) -> EntrySteps {
        EntrySteps {
            steps: Steps::Mixed,
            part,
        }
    }

    /// The steps with one of the two numbers `rows` of rows a request, on one GPU.
    pub(crate) const fn each(rows: [u64; 2]) -> EntrySteps {
        EntrySteps {
            steps: Steps::Each(rows),
            part: WHOLE,
        }
    }

    /// Where an application has the kernel `name` of `family` run.
    pub const fn kernel<const K: usize>(
        family: &'static KernelFamily<K>,
        name: &'static str,
    ) -> EntrySteps {
        EntrySteps {
            steps: Steps::Kernel(&family.kernels, name),
            part: family.coverage().part,
        }
    }

    /// Whether a step of the size `of` is one of them for an application with this choice.
    fn holds(&self, of: BatchBucketWire, choice: &KernelChoice<'_>) -> bool {
        of.requests <= KEPT_PICKS as u64
            && match self.steps {
                Steps::Of(rule) => rule.holds(of),
                Steps::Mixed => of.requests < of.tokens,
                Steps::Each(rows) => rows.iter().any(|n| of.tokens == of.requests * n),
                Steps::Kernel(kernels, name) => match choice.runs(kernels, of) {
                    Runs::One(k, _) => kernels[k].name == name,
                    Runs::None | Runs::Several => false,
                },
            }
    }

    /// The same for an application: with its choice, or with its step sizes alone where it has none
    /// to make.
    pub fn among<'a>(self, choice: impl Chooses<'a>) -> PlaceAmong<'a> {
        PlaceAmong {
            place: self,
            choice: choice.choice(),
        }
    }
}

/// Why a kernel has no entry, or none at a step size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NoEntry {
    /// The step size; none for a fault of the whole contract.
    pub at: Option<BatchBucketWire>,
    /// Why.
    pub why: &'static str,
}

impl From<&'static str> for NoEntry {
    fn from(why: &'static str) -> NoEntry {
        NoEntry { at: None, why }
    }
}

impl std::fmt::Display for NoEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(BatchBucketWire { requests, tokens }) = self.at {
            write!(f, "at {requests} requests, {tokens} rows: ")?;
        }
        f.write_str(self.why)
    }
}

impl From<NoEntry> for String {
    fn from(why: NoEntry) -> String {
        why.to_string()
    }
}

/// What an application gives a place: its choice, or its step sizes alone.
pub trait Chooses<'a> {
    /// The same as a choice.
    fn choice(self) -> KernelChoice<'a>;
}

impl<'a> Chooses<'a> for KernelChoice<'a> {
    fn choice(self) -> KernelChoice<'a> {
        self
    }
}

impl<'a> Chooses<'a> for &'a [BatchBucketWire] {
    fn choice(self) -> KernelChoice<'a> {
        KernelChoice::of_sizes(self)
    }
}

/// A place, and what an application says of the kernels.
#[derive(Clone, Copy, Debug)]
pub struct PlaceAmong<'a> {
    place: EntrySteps,
    choice: KernelChoice<'a>,
}

impl PlaceAmong<'_> {
    /// The step sizes of the application at which the kernel is right and runs.
    pub fn sizes(&self) -> Vec<BatchBucketWire> {
        let all = self.choice.classes.iter().copied();
        all.filter(|c| self.place.holds(*c, &self.choice)).collect()
    }

    /// Those that an entry covers here. `built` asks its contract for a variant of a size: builds
    /// of the library are for some numbers of rows, and no rule of a place names those.
    ///
    /// # Errors
    /// The first size that the contract refuses for another reason than that no build takes so many
    /// rows: the place says that the kernel runs there, so one of the two is wrong.
    pub fn step_sizes(
        &self,
        built: &dyn Fn(BatchBucketWire) -> Result<(), &'static str>,
    ) -> Result<Vec<BatchBucketWire>, NoEntry> {
        let mut out = vec![];
        for at in self.sizes() {
            match built(at) {
                Ok(()) => out.push(at),
                Err(NO_BUILD) => {}
                Err(why) => return Err(NoEntry { at: Some(at), why }),
            }
        }
        Ok(out)
    }

    /// The part of the operations.
    pub fn part(&self) -> PartPatternWire {
        self.place.part
    }
}

/// **`choice`, checked while its application compiles** against `operations`, each by the kernels
/// that do it: of several that are right at a step size a line says which runs, and each line names
/// a kernel of them and decides somewhere.
///
/// # Panics
/// As the application compiles: one of those is not so ([`KernelChoice::check`]).
pub const fn checked<'a>(
    choice: KernelChoice<'a>,
    operations: &[&[KernelApplicability]],
) -> KernelChoice<'a> {
    let (mut check, mut o) = (choice.check(KEPT_PICKS as u64), 0);
    while o < operations.len() {
        check = check.operation(operations[o], choice.classes);
        o += 1;
    }
    check.end()
}

/// The whole operation.
const WHOLE: PartPatternWire = PartPatternWire::Whole;
/// Each of two GPUs computes the whole operation for itself.
const COPY: PartPatternWire = PartPatternWire::Copy { count: 2 };
/// Each of two GPUs computes half of the outputs.
const HALF_OUT: PartPatternWire = PartPatternWire::Split {
    axis: AxisWire::Output,
    count: 2,
};
/// Each of two GPUs sums over half of the inputs; an all-reduce joins them.
const HALF_SUM: PartPatternWire = PartPatternWire::Split {
    axis: AxisWire::Reduction,
    count: 2,
};

/// Every step.
const ANY: BatchBucketRange = BatchBucketRange::ANY;
/// A step with a token of each request: every row gives one.
const A_TOKEN_EACH: BatchBucketRange = BatchBucketRange::A_TOKEN_A_REQUEST;

/// One GPU, every step.
pub const ONE_GPU: EntrySteps = EntrySteps::of(ANY, WHOLE);
/// One GPU, a token of each request.
pub const ONE_GPU_DECODE: EntrySteps = EntrySteps::of(A_TOKEN_EACH, WHOLE);
/// One GPU, more rows than picks.
pub const ONE_GPU_MIXED: EntrySteps = EntrySteps::mixed(WHOLE);

/// Steps of `from` to `to` rows.
pub const fn rows(from: u64, to: u64) -> BatchBucketRange {
    BatchBucketRange::ANY.with_tokens(from, to)
}

/// Steps of `from` to `to` rows of up to 32 requests with a run of rows each: a list of blocks has
/// one for each 8 rows, and one more for each of 32 requests (`BLOCKS` of `recurrent_runs.rs`).
const fn runs(from: u64, to: u64) -> BatchBucketRange {
    rows(from, to).with_requests(1, 32)
}

/// The steps with a gather of the rows that emit. Of one row there is nothing to gather.
const EMITTING: BatchBucketRange = rows(2, u64::MAX);
/// Qwen3.6-35B-A3B's recurrent layers and its attention over several rows of a request, each of
/// which goes on from the row before: prompts in pieces.
const PIECES_OF_ROWS: BatchBucketRange = runs(512, 2_048);

/// **Its experts, a kernel for each tile that vLLM takes**: the tile whose number of rows is
/// nearest to the step's, the smaller of two as near. The rules are vLLM's ranges, and no class
/// lies between them. vLLM takes the tile of 8 rows for up to 12; without an order by expert our
/// contracts hold 8 rows and no more (`SPARE` of `few_rows_experts_034`). The contracts without the
/// shared expert have none for more than 8 rows.
pub(crate) const EXPERT_TILES: &KernelFamily<6> = &KernelFamily::among(&[], WHOLE, TILES);
const TILES: [KernelApplicability; 6] = [
    KernelApplicability::always("2 rows", rows(1, 3)),
    KernelApplicability::always("4 rows", rows(4, 6)),
    KernelApplicability::always("8 rows", rows(7, 8)),
    KernelApplicability::always("32 rows", rows(29, 40)),
    KernelApplicability::always("512 rows", rows(385, 768)),
    KernelApplicability::always("2048 rows", rows(1_793, 2_560)),
];
/// **The FP8 checkpoint's products**: vLLM's kernel for a few rows, whose operands are exchanged,
/// and its other one in several builds, each called by the rows that DeepGEMM's rule names it for
/// (`kernels/sm90-fp8-linear/picks.txt`). All are right at every size (`fp8_matmul`,
/// `fp8_many_rows`), and which one runs an application says. The recurrent layers' product, of two
/// weights:
pub const FP8_PRODUCT_IN_2: &KernelFamily<6> = &KernelFamily::among(&[], WHOLE, IN_2);
const IN_2: [KernelApplicability; 6] = [
    everywhere("recurrent_in, few rows"),
    everywhere("recurrent_in, 32 rows"),
    everywhere("recurrent_in, 64 rows"),
    everywhere("recurrent_in, 96 rows"),
    everywhere("recurrent_in, 512 rows"),
    everywhere("recurrent_in, 4096 rows"),
];
/// The attention's, of three.
pub const FP8_PRODUCT_IN_3: &KernelFamily<7> = &KernelFamily::among(&[], WHOLE, IN_3);
const IN_3: [KernelApplicability; 7] = [
    everywhere("attention_in, few rows"),
    everywhere("attention_in, 32 rows"),
    everywhere("attention_in, 64 rows"),
    everywhere("attention_in, 96 rows"),
    everywhere("attention_in, 512 rows"),
    everywhere("attention_in, 2048 rows"),
    everywhere("attention_in, 4096 rows"),
];
/// The product behind both, of one.
pub const FP8_PRODUCT_OUT: &KernelFamily<8> = &KernelFamily::among(&[], WHOLE, OUT);
const OUT: [KernelApplicability; 8] = [
    everywhere("layer_out, few rows"),
    everywhere("layer_out, 32 rows"),
    everywhere("layer_out, 64 rows"),
    everywhere("layer_out, 96 rows"),
    everywhere("layer_out, 512 rows"),
    everywhere("layer_out, 1024 rows"),
    everywhere("layer_out, 2048 rows"),
    everywhere("layer_out, 4096 rows"),
];
/// A kernel that is right at every step.
const fn everywhere(name: &'static str) -> KernelApplicability {
    KernelApplicability::always(name, ANY)
}
/// **Its experts**: without an order for up to 7 rows, since the kernel has room for 256 entries
/// and each row takes 36 (`SPARE` of `folded_experts_fp8`), and in vLLM's order by expert at every
/// size, on its tile for 8 rows, on that for 17 to 64 and on the one for more.
pub const FP8_EXPERTS: &KernelFamily<4> = &KernelFamily::among(&[], WHOLE, FP8_TILES);
const FP8_TILES: [KernelApplicability; 4] = [
    KernelApplicability::always("experts, no order", rows(1, 7)),
    everywhere("experts, 8 rows"),
    everywhere("experts, 64 rows"),
    everywhere("experts, more rows"),
];
/// **Its recurrent layers**: one token a request on vLLM's two kernels by themselves, and pieces of
/// prompts, with a text of its own for each size from 4,096 rows on, whose blocks are more.
pub const FP8_RUNS: &KernelFamily<7> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        KernelApplicability::always("a row a request", A_TOKEN_EACH),
        KernelApplicability::always("pieces", runs(33, 2_048)),
        KernelApplicability::always("pieces of 4096 rows", runs(4_096, 4_096)),
        KernelApplicability::always("pieces of 6144 rows", runs(6_144, 6_144)),
        KernelApplicability::always("pieces of 8192 rows", runs(8_192, 8_192)),
        KernelApplicability::always("pieces of 12288 rows", runs(12_288, 12_288)),
        KernelApplicability::always("pieces of 16384 rows", runs(16_384, 16_384)),
    ],
);
/// **The norm behind its recurrent layers**, in vLLM's three builds, of which each is right at
/// every size (`gate::gated_norm`): a block takes 1, 2 or 4 rows.
pub const FP8_NORM: &KernelFamily<3> = &KernelFamily::among(&[], WHOLE, ROWS_A_BLOCK);
const ROWS_A_BLOCK: [KernelApplicability; 3] = [
    everywhere("recurrent_norm, 1 row a block"),
    everywhere("recurrent_norm, 2 rows a block"),
    everywhere("recurrent_norm, 4 rows a block"),
];
/// **Its attention**: the keys of a request in parts, for tokens and for prompts of up to 512 rows,
/// with numbers of its own for each size. All keys in one part are right at every size.
pub const FP8_ATTENTION: &KernelFamily<13> = &KernelFamily::among(&[], WHOLE, KEYS);
const KEYS: [KernelApplicability; 13] = [
    split("fa3_prepare_varlen_w1.r1", &FA3_PREPARE_VARLEN_W1, 1),
    split("fa3_prepare_varlen_w1.r2", &FA3_PREPARE_VARLEN_W1, 2),
    split("fa3_prepare_varlen_w1.r3", &FA3_PREPARE_VARLEN_W1, 3),
    split("fa3_prepare_varlen_w1.r4", &FA3_PREPARE_VARLEN_W1, 4),
    split("fa3_prepare_varlen_w1.r7", &FA3_PREPARE_VARLEN_W1, 7),
    split("fa3_prepare_varlen_w1.r8", &FA3_PREPARE_VARLEN_W1, 8),
    split("fa3_prepare_varlen_w1.r16", &FA3_PREPARE_VARLEN_W1, 16),
    split("fa3_prepare_varlen_w1.r24", &FA3_PREPARE_VARLEN_W1, 24),
    split("fa3_prepare_varlen_w2.r32", &FA3_PREPARE_VARLEN_W2, 32),
    split("fa3_prepare_varlen_w2.r64", &FA3_PREPARE_VARLEN_W2, 64),
    split("fa3_prepare_varlen_w2.r96", &FA3_PREPARE_VARLEN_W2, 96),
    split("fa3_prepare_varlen_w2.r512", &FA3_PREPARE_VARLEN_W2, 512),
    one_part("flash_rows", &FA3_PREPARE_VARLEN_W2),
];

/// Its two products have builds for the same numbers of rows.
const fn prompts_in_parts(name: &'static str, rows: u64) -> KernelApplicability {
    KernelApplicability {
        builds: BuildTokens::OfTokens(LT_DSV2_MLA_UK),
        ..split(name, &FA3_PREPARE_VARLEN_W2, rows)
    }
}
const fn decode_in_parts(name: &'static str, build: &Binary, rows: u64) -> KernelApplicability {
    KernelApplicability {
        supported: BatchBucketRange {
            a_token_a_request: true,
            ..split(name, build, rows).supported
        },
        ..split(name, build, rows)
    }
}
/// Of `rows` rows of up to `requests` requests, each with any number of rows. The numbers of two
/// requests or of one are those of no other step.
const fn drafts_in_parts(
    name: &'static str,
    build: &Binary,
    rows: u64,
    requests: u64,
) -> KernelApplicability {
    let from = if requests < 3 { requests } else { 3 };
    let to = if requests < 3 {
        requests
    } else {
        scheduled(build)
    };
    KernelApplicability::always(
        name,
        BatchBucketRange::ANY
            .with_requests(from, to)
            .with_tokens(rows, rows),
    )
}
/// **DeepSeek-V2-Lite's attention**, with one schedule a step for a token of each request: with the
/// request's keys in parts, on a build without a causal mask, so right for one row a request alone;
/// its numbers are of one number of rows each. With draft tokens a request has several rows: parts
/// too, on the build with the mask, and so with prompts in pieces, by a contract that takes a
/// request with more than 512 rows another way.
pub const SIX_PIECES_ATTENTION: &KernelFamily<27> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        decode_in_parts("latent_split_1", &FA3_PREPARE_VARLEN_W1, 1),
        decode_in_parts("latent_split_2", &FA3_PREPARE_VARLEN_W1, 2),
        decode_in_parts("latent_split_3", &FA3_PREPARE_VARLEN_W1, 3),
        decode_in_parts("latent_split_4", &FA3_PREPARE_VARLEN_W1, 4),
        decode_in_parts("latent_split_8", &FA3_PREPARE_VARLEN_W1, 8),
        decode_in_parts("latent_split_16", &FA3_PREPARE_VARLEN_W1, 16),
        decode_in_parts("latent_split_24", &FA3_PREPARE_VARLEN_W1, 24),
        decode_in_parts("latent_split_32", &FA3_PREPARE_VARLEN_W2, 32),
        drafts_in_parts("latent_drafts_2", &FA3_PREPARE_VARLEN_W1, 2, 1),
        drafts_in_parts("latent_drafts_4", &FA3_PREPARE_VARLEN_W1, 4, 3),
        drafts_in_parts("latent_drafts_8", &FA3_PREPARE_VARLEN_W1, 8, 7),
        drafts_in_parts("latent_drafts_16", &FA3_PREPARE_VARLEN_W1, 16, 15),
        drafts_in_parts("latent_drafts_24", &FA3_PREPARE_VARLEN_W1, 24, 23),
        drafts_in_parts("latent_drafts_32", &FA3_PREPARE_VARLEN_W1, 32, 31),
        drafts_in_parts("latent_drafts_48", &FA3_PREPARE_VARLEN_W2, 48, 32),
        drafts_in_parts("latent_drafts_64", &FA3_PREPARE_VARLEN_W2, 64, 32),
        drafts_in_parts("latent_drafts_96", &FA3_PREPARE_VARLEN_W2, 96, 32),
        drafts_in_parts("latent_drafts_128", &FA3_PREPARE_VARLEN_W2, 128, 32),
        prompts_in_parts("latent_rows_256", 256),
        prompts_in_parts("latent_rows_512", 512),
        prompts_in_parts("latent_rows_768", 768),
        prompts_in_parts("latent_rows_1024", 1024),
        prompts_in_parts("latent_rows_1536", 1536),
        prompts_in_parts("latent_rows_2048", 2048),
        prompts_in_parts("latent_rows_4096", 4096),
        prompts_in_parts("latent_rows_8192", 8192),
        prompts_in_parts("latent_rows_16384", 16_384),
    ],
);
/// **Its queries and its latents**: one product of the library with both weights up to 512 rows,
/// 0.10 to 0.13 ms less a step on an H100 with the launch behind them, and one for each from there
/// on, where the joined one is slower (0.34 ms at 8,192 rows).
pub const SIX_PIECES_ROW: &KernelFamily<2> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        KernelApplicability::always("one row", rows(1, 512)),
        KernelApplicability::always("a row each", rows(513, 16_384)),
    ],
);
/// **Its experts**: each size has an entry of its own, since the first launch is one build for all
/// of them.
pub const SIX_PIECES_EXPERTS: &KernelFamily<21> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        KernelApplicability::always("halved_experts_live_1", rows(1, 1)),
        KernelApplicability::always("halved_experts_live_2", rows(2, 2)),
        KernelApplicability::always("halved_experts_live_3", rows(3, 3)),
        KernelApplicability::always("halved_experts_live_4", rows(4, 4)),
        KernelApplicability::always("halved_experts_live_8", rows(8, 8)),
        KernelApplicability::always("halved_experts_live_16", rows(16, 16)),
        KernelApplicability::always("halved_experts_live_24", rows(24, 24)),
        KernelApplicability::always("halved_experts_live_32", rows(32, 32)),
        KernelApplicability::always("halved_experts_live_48", rows(48, 48)),
        KernelApplicability::always("halved_experts_live_64", rows(64, 64)),
        KernelApplicability::always("halved_experts_live_96", rows(96, 96)),
        KernelApplicability::always("halved_experts_live_128", rows(128, 128)),
        KernelApplicability::always("halved_experts_live_256", rows(256, 256)),
        KernelApplicability::always("halved_experts_live_512", rows(512, 512)),
        KernelApplicability::always("halved_experts_live_768", rows(768, 768)),
        KernelApplicability::always("halved_experts_live_1024", rows(1024, 1024)),
        KernelApplicability::always("halved_experts_live_1536", rows(1536, 1536)),
        KernelApplicability::always("halved_experts_live_2048", rows(2048, 2048)),
        KernelApplicability::always("halved_experts_live_4096", rows(4096, 4096)),
        KernelApplicability::always("halved_experts_live_8192", rows(8192, 8192)),
        KernelApplicability::always("halved_experts_live_16384", rows(16_384, 16_384)),
    ],
);
/// **The attention of its draft head**, whose drafting pass has a row of each request: with the
/// keys in parts, on the build for heads of 128 numbers. Its numbers are of one number of rows
/// each.
pub const DRAFT_HEAD_ATTENTION: &KernelFamily<12> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        decode_in_parts("draft_head_split_1", &FA3_PREPARE_VARLEN_W1, 1),
        decode_in_parts("draft_head_split_2", &FA3_PREPARE_VARLEN_W1, 2),
        decode_in_parts("draft_head_split_3", &FA3_PREPARE_VARLEN_W1, 3),
        decode_in_parts("draft_head_split_4", &FA3_PREPARE_VARLEN_W1, 4),
        decode_in_parts("draft_head_split_7", &FA3_PREPARE_VARLEN_W1, 7),
        decode_in_parts("draft_head_split_8", &FA3_PREPARE_VARLEN_W1, 8),
        decode_in_parts("draft_head_split_15", &FA3_PREPARE_VARLEN_W1, 15),
        decode_in_parts("draft_head_split_16", &FA3_PREPARE_VARLEN_W1, 16),
        decode_in_parts("draft_head_split_23", &FA3_PREPARE_VARLEN_W1, 23),
        decode_in_parts("draft_head_split_24", &FA3_PREPARE_VARLEN_W1, 24),
        decode_in_parts("draft_head_split_31", &FA3_PREPARE_VARLEN_W1, 31),
        decode_in_parts("draft_head_split_32", &FA3_PREPARE_VARLEN_W2, 32),
    ],
);

/// One GPU, one row a request: a kernel of Qwen3.6-35B-A3B that takes one row a request, or gives a
/// token for every row.
pub const UP_TO_32_ROWS: EntrySteps = ONE_GPU_DECODE;
/// One GPU, prompts in pieces alone: a kernel for several rows of a request.
pub const IN_PIECES: EntrySteps = EntrySteps::of(PIECES_OF_ROWS, WHOLE);
/// One GPU, every step: a kernel of it that does not ask which request a row is of.
pub const UP_TO_32_AND_PIECES: EntrySteps = ONE_GPU;
/// One GPU, the steps with a gather of the rows that emit.
pub const EMITTING_AND_PIECES: EntrySteps = EntrySteps::of(EMITTING, WHOLE);

/// **The recurrent layers over prompts in pieces, on a server that tries draft tokens**: a step
/// where the other requests have a token each, and one where they submit draft tokens beside the
/// pieces and keep a state after each. Both are right at every size with pieces, and which one a
/// size has an application says. A request with no more tokens than it has places for a state goes
/// through the second as one with draft tokens does.
pub const FP8_PIECES: &KernelFamily<2> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        KernelApplicability::always("pieces alone", runs(33, 16_384)),
        KernelApplicability::always("pieces beside draft tokens", runs(33, 16_384)),
    ],
);
/// The second by the text that it takes: a list of blocks has 288 places for up to 2,048 rows, and
/// each longer step has a list of its own.
pub const FP8_BESIDE: &KernelFamily<6> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        KernelApplicability::always("conv_beside", runs(33, 2_048)),
        KernelApplicability::always("conv_beside_4096", runs(4_096, 4_096)),
        KernelApplicability::always("conv_beside_6144", runs(6_144, 6_144)),
        KernelApplicability::always("conv_beside_8192", runs(8_192, 8_192)),
        KernelApplicability::always("conv_beside_12288", runs(12_288, 12_288)),
        KernelApplicability::always("conv_beside_16384", runs(16_384, 16_384)),
    ],
);
/// **The recurrent layers' rule over draft tokens**: vLLM spreads a head of the state over the most
/// blocks that twice the card's cores hold: four for one and two requests, two for up to four, and
/// one for more.
pub const DRAFT_DELTA_RULE: &KernelFamily<3> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        KernelApplicability::always("gated_delta_drafts_2", DRAFT_ROWS.with_requests(1, 2)),
        KernelApplicability::always("gated_delta_drafts_4", DRAFT_ROWS.with_requests(3, 4)),
        KernelApplicability::always("gated_delta_drafts_32", DRAFT_ROWS.with_requests(5, 32)),
    ],
);
/// A step over draft tokens: a request has at most 9 rows (`STEP` of `recurrent_drafts.rs`).
const DRAFT_ROWS: BatchBucketRange = BatchBucketRange::ANY
    .with_requests(1, 32)
    .with_tokens(4, 128);
/// **The attention over draft tokens**: the keys of a request in parts, with numbers of their own
/// for each size, as [`FP8_ATTENTION`] has them for the others.
pub const DRAFT_ATTENTION: &KernelFamily<7> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        KernelApplicability::always("flash_drafts_4", rows(4, 4).with_requests(1, 1)),
        KernelApplicability::always("flash_drafts_8", rows(8, 8).with_requests(2, 2)),
        KernelApplicability::always("flash_drafts_16", rows(16, 16).with_requests(3, 31)),
        KernelApplicability::always("flash_drafts_32", rows(32, 32).with_requests(3, 31)),
        KernelApplicability::always("flash_drafts_64", rows(64, 64).with_requests(3, 31)),
        KernelApplicability::always("flash_drafts_96", rows(96, 96).with_requests(3, 31)),
        KernelApplicability::always("flash_drafts_128", rows(128, 128).with_requests(3, 62)),
    ],
);

// Two GPUs have the steps of one. What only two of them have is the part of an operation that each
// computes.

/// Two GPUs, every step: one launch over both, or on the one that has the value.
pub const TWO_GPU: EntrySteps = ONE_GPU;
/// Two GPUs, a token of each request, over both.
pub const TWO_GPU_DECODE: EntrySteps = ONE_GPU_DECODE;
/// Two GPUs, more rows than picks, over both.
pub const TWO_GPU_MIXED: EntrySteps = ONE_GPU_MIXED;
/// Two GPUs, every step, each for itself.
pub const TWO_GPU_COPY: EntrySteps = EntrySteps::of(ANY, COPY);
/// Two GPUs, more rows than picks, each for itself.
pub const TWO_GPU_MIXED_COPY: EntrySteps = EntrySteps::mixed(COPY);
/// Two GPUs, every step, half of the outputs or of the heads each.
pub const TWO_GPU_HALF: EntrySteps = EntrySteps::of(ANY, HALF_OUT);
/// Two GPUs, every step, half of the sum each.
pub const TWO_GPU_REDUCE_HALF: EntrySteps = EntrySteps::of(ANY, HALF_SUM);
/// Two GPUs, a token of each request, half of the outputs each.
pub const TWO_GPU_DECODE_HALF: EntrySteps = EntrySteps::of(A_TOKEN_EACH, HALF_OUT);
/// Two GPUs, more rows than picks, half of the outputs each.
pub const TWO_GPU_MIXED_HALF: EntrySteps = EntrySteps::mixed(HALF_OUT);
/// The most requests that FlashAttention-3's schedule lays with `build`: of each 32 threads the
/// last one writes nothing (`flash_prepare_scheduler.cu`, `kNumBatchPerWarp`), so what the
/// attention reads of a request beyond them was never written. The threads are the build's own, so
/// no rule names a number of its own.
const fn scheduled(build: &Binary) -> u64 {
    let threads = build.block[0] as u64;
    threads - threads / 32
}

/// FlashAttention-3 with the keys of a request in up to 32 parts, on the schedule of `build`. Its
/// contract has its numbers for a step of `rows` rows and no other: those for one request, for two,
/// or the ones that are the same for any more (`flash_split::parts`).
const fn split(name: &'static str, build: &Binary, rows: u64) -> KernelApplicability {
    let (from, to) = if rows < 3 {
        (rows, rows)
    } else {
        (3, scheduled(build))
    };
    KernelApplicability::always(
        name,
        BatchBucketRange::ANY
            .with_requests(from, to)
            .with_tokens(rows, rows),
    )
}

/// The same with the keys in one part.
const fn one_part(name: &'static str, build: &Binary) -> KernelApplicability {
    KernelApplicability::always(
        name,
        BatchBucketRange::ANY.with_requests(1, scheduled(build)),
    )
}

/// **Llama's attention on one GPU**: with several parts at the sizes that a contract is written
/// for, and with one at every size, on two builds of which the first has room for fewer requests.
pub const ONE_GPU_ATTENTION: &KernelFamily<5> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        split("fa3_prepare_varlen_w1_split", &FA3_PREPARE_VARLEN_W1, 1),
        split("fa3_prepare_varlen_w1_split_8", &FA3_PREPARE_VARLEN_W1, 8),
        split("fa3_prepare_varlen_w2_split", &FA3_PREPARE_VARLEN_W2, 32),
        one_part("fa3_prepare_varlen_w1", &FA3_PREPARE_VARLEN_W1),
        one_part("fa3_prepare_varlen_w2", &FA3_PREPARE_VARLEN_W2),
    ],
);
/// **Qwen3.6-35B-A3B's attention on one GPU with its keys in parts and one schedule a step**, for
/// the sizes that a contract is written for. No server has it yet.
pub const SPLIT_ONCE: &KernelFamily<6> = &KernelFamily::among(
    &[],
    WHOLE,
    [
        split("fa3_prepare_varlen_w1.r1", &FA3_PREPARE_VARLEN_W1, 1),
        split("fa3_prepare_varlen_w1.r2", &FA3_PREPARE_VARLEN_W1, 2),
        split("fa3_prepare_varlen_w1.r4", &FA3_PREPARE_VARLEN_W1, 4),
        split("fa3_prepare_varlen_w1.r8", &FA3_PREPARE_VARLEN_W1, 8),
        split("fa3_prepare_varlen_w2.r32", &FA3_PREPARE_VARLEN_W2, 32),
        split("fa3_prepare_varlen_w2.r512", &FA3_PREPARE_VARLEN_W2, 512),
    ],
);
/// **The half of it on each of two GPUs**, for which no contract has several parts.
pub const TWO_GPU_ATTENTION: &KernelFamily<2> = &KernelFamily::among(
    &[],
    HALF_OUT,
    [
        one_part("fa3_prepare_varlen_w1_half", &FA3_PREPARE_VARLEN_W1),
        one_part("fa3_prepare_varlen_w2_half", &FA3_PREPARE_VARLEN_W2),
    ],
);

#[cfg(test)]
#[path = "places_tests.rs"]
mod tests;
