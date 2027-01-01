//! Llama 3.1 on two H100s: the settings of [`H100`], and what two GPUs need beside them. It is a
//! target of its own because it is not served: a start is refused for what [`TWO_STAND_INS`] names.
use crate::llama::size;
use crate::{CARD, H100};
use coral_kernel_h100::catalog::{catalog_for, checked};
use coral_model_llama31::tp2::HALVES;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::TokenModel;
use coral_server_startup::{BootConfig, Application, Card, WorldConfig};
use coral_server_device_h100::NCCL;

/// The step sizes: one token of one request, and up to 512 rows for 32 requests with prompts.
const SIZES: [BatchBucketWire; 2] = [size(1, 1), size(32, 512)];

/// Which kernel of the attention runs at those sizes: a token of one request on the build with the
/// smaller blocks, which has room for up to 31 requests. The first line is for a whole attention on
/// one GPU, which this target never runs and whose entries the card's list has too.
const KERNELS: KernelChoice<'static> = checked(KernelChoice {
    classes: &SIZES,
    preferences: &[
        ("fa3_prepare_varlen_w1_split", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w1_half", BatchBucketRange::ANY),
    ],
});

/// **Llama 3.1 on two H100s.** Each GPU computes half of the heads and of the columns, and NCCL,
/// NVIDIA's collective library, joins the halves.
pub const H100_TWO: Application = Application {
    name: "h100-two",
    card: Card {
        several: Some(NCCL),
        ..CARD
    },
    catalog: || catalog_for(2, KERNELS),
    plans: |source, m, kernels, at, copies| plans_on_two(source, m, kernels, at)?.planned(copies),
    stand_ins: TWO_STAND_INS,
    config: BootConfig {
        // Few pages, since nothing has run on two GPUs yet: 4,096 for each GPU, 8,192 in all. Each
        // GPU holds half of every page.
        world: WorldConfig {
            devices: 2,
            ranks: 2,
            max_pages: Some(4_096),
            ..H100.config.world
        },
        ..H100.config
    },
    ..H100
};

const _: () = assert!(H100_TWO.config.right_for(&H100_TWO.card));

/// **What stands between [`H100_TWO`] and being served**, one line each. The change that supplies a
/// missing piece removes its line.
pub const TWO_STAND_INS: &[&str] = &[
    "the Core lead has not signed it as a served target",
    "two H100s never opened: no card has run cuBLASLt's handle for a second GPU, nor shown that libnvidia-ml is all that NCCL loads beside the driver's files",
    "no card has seen the tuner that NCCL takes from us (SHA-256 5a1e1dc0..): that needs a run on two H100s where each of its nine lines gives the pair it forces",
    "no step plan of any model was compared on two H100s",
    "no calculation shows that the allowance of its contract is wide enough for a right kernel of a half of the attention",
];

/// The plans on two cards: Llama's operators split in halves as the model's crate says.
///
/// # Errors
/// The builder's own word.
pub fn plans_on_two(
    _: ConfigReader,
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus(m, &Parallelism::of(&[2], &HALVES), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}
