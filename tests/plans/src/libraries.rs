//! **The libraries that the serving roots make**: a plan is checked here against what a root itself
//! picks (its `impl RootPicks`), so a test and a server cannot part. `K` names the kernels of a
//! card; without one a library declares none, and no plan with a kernel of a device opens.
use coral_deepseek4_h100_session::H100DeepSeek4;
use coral_qwen36_h100_fp8_session::H100Qwen36Fp8;
use coral_shared_h100::H100Lm;
use coral_rewrite_dense::partition::law::Partition;
use coral_shared_mi210::Mi210Lm;
use coral_plan_ir::plugin::kernels::NoKernels;
use coral_plan_ir::plugin::Plugins;
use coral_runtime_serving::{Cons, RootPicks};

pub use coral_kernel_host::weights::{weight_kernels as host_kernel, WeightKernels as LmHost};
pub use coral_rewrite_dense::partition::laws::PartitionLaws as LmLaws;
pub use coral_op_dense::operators::{DenseOperators as LmOperators, DensePositions as LmHeld};

/// The library of the root whose picks are `P`, with the kernels `K` in place of its card's.
pub type LibraryWith<P, K> = Plugins<
    <P as RootPicks>::Operators,
    <P as RootPicks>::Laws,
    <P as RootPicks>::Codecs,
    Cons<<P as RootPicks>::Rule, ()>,
    <P as RootPicks>::Stores,
    K,
>;

/// The MI210's, for dense language models.
pub type LmLibrary<K = NoKernels> = LibraryWith<Mi210Lm, K>;
/// The H100's, for dense language models.
pub type H100LmLibrary<K = NoKernels> = LibraryWith<H100Lm, K>;
/// Its decode rule.
pub type LmRule = <Mi210Lm as RootPicks>::Rule;
/// Its number formats.
pub type LmCodecs = <Mi210Lm as RootPicks>::Codecs;
/// Its kinds of kept state.
pub type LmKept = <Mi210Lm as RootPicks>::Stores;
/// The law of its splits over several GPUs.
pub type LmLaw = Partition<LmHeld>;

/// The H100's, for Qwen3.6 with FP8 weights.
pub type Fp8Library<K = NoKernels> = LibraryWith<H100Qwen36Fp8, K>;
/// Its decode rule, for a server with draft tokens too.
pub type Fp8Rule = <H100Qwen36Fp8 as RootPicks>::Rule;
/// Its number formats.
pub type Fp8Codecs = <H100Qwen36Fp8 as RootPicks>::Codecs;

/// The four H100s', for DeepSeek-V4 with its drafter and without.
pub type V4Library<K = NoKernels> = LibraryWith<H100DeepSeek4, K>;
/// Its decode rule.
pub type V4Rule = <H100DeepSeek4 as RootPicks>::Rule;
/// Its number formats.
pub type V4Codecs = <H100DeepSeek4 as RootPicks>::Codecs;
