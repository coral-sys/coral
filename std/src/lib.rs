//! Coral's standard library: reference models, operators, rewrite laws and GPU drivers.
//!
//! Use it beside `coral-sdk`, whose library is `coral`: the traits that the models, the operators
//! and the laws here implement are there. Each module needs the feature of its name, and no
//! feature is on by default.
//!
//! Every name is Coral's own item, not a copy.
//!
//! A module without its feature is not there.
#![cfg_attr(
    not(feature = "driver-cuda"),
    doc = "So this does not compile:\n\n```compile_fail,E0432\nuse coral_std::drivers::cuda;\n```"
)]
#![cfg_attr(
    not(feature = "policy-prefix-cache"),
    doc = "\n\nNor does this:\n\n```compile_fail,E0432\nuse coral_std::policies;\n```"
)]
#![forbid(unsafe_code)]

/// Reference models. Each value here reads a model's `config.json` and gives its graph as plain
/// data (`coral::model::reference_of`), and all but block diffusion also what a planner takes
/// (`coral::model::TokenFamily::read`).
///
/// The graph is the model's specification. It is read against the authors' code and tested, not
/// proved.
pub mod models {
    /// DeepSeek-V2, in the form of DeepSeek-V2-Lite. Feature `model-deepseek2`.
    #[cfg(feature = "model-deepseek2")]
    pub mod deepseek2 {
        pub use coral_model_deepseek2::DeepSeek;
    }

    /// DeepSeek-V4, in the form of DeepSeek-V4-Flash. Feature `model-deepseek4`.
    #[cfg(feature = "model-deepseek4")]
    pub mod deepseek4 {
        pub use coral_model_deepseek4::{DeepSeek4, WindowReads};
    }

    /// A small model of block diffusion: its reference graph alone. Feature `model-diffusion`.
    #[cfg(feature = "model-diffusion")]
    pub mod diffusion {
        pub use coral_model_diffusion::graph::BlockDiffusion;
    }

    /// Gemma 3, for text and for text with pictures. Feature `model-gemma3`.
    #[cfg(feature = "model-gemma3")]
    pub mod gemma3 {
        pub use coral_model_gemma3::graph::Gemma3Window;
        pub use coral_model_gemma3::pictures::Gemma3Pictures;
    }

    /// Llama 3.1. Feature `model-llama31`.
    #[cfg(feature = "model-llama31")]
    pub mod llama31 {
        pub use coral_model_llama31::Llama31;
    }

    /// Qwen3.6, with 16-bit and with FP8 weights. Feature `model-qwen36`.
    #[cfg(feature = "model-qwen36")]
    pub mod qwen36 {
        pub use coral_model_qwen36::{Qwen36, Qwen36Fp8};
    }
}

/// **An operator's promises hold only for code that Verus checked; an unchecked implementation can
/// give wrong tokens.** That is so of `coral::author::library::operator` and of
/// `shaped::shaped::Meaning` here.
///
/// The operators here are checked. Each says what it computes over the real numbers, for proofs
/// and for the library of a deployment. Specifications have no form in plain Rust, so they come
/// with their modules.
pub mod ops {
    /// The operators of a decoder model, and the choice of the next token. Feature `ops-dense`.
    #[cfg(feature = "ops-dense")]
    pub mod dense {
        pub use coral_op_dense::{
            activation, affine, angles, attention, attention_rows, attention_scaled, choice,
            choice_in_parts, copy, experts, feed_token, first_largest, gate, gated, gelu,
            layer_norm, leaf, linear, lookup_or_auxiliary, lookup_rows, mean_rows, mla, norm,
            norm_plus_one, operators, places, recurrent, rotate, routed, sample, scale, sections,
            swap_axes,
        };
    }

    /// The operators of hyper-connections. Feature `ops-hyper-connections`.
    #[cfg(feature = "ops-hyper-connections")]
    pub mod hyper_connections {
        pub use coral_op_hyper_connections::mixing;
    }

    /// The operators that round to FP8 and FP4. Feature `ops-quant`.
    #[cfg(feature = "ops-quant")]
    pub mod quant {
        pub use coral_op_quant::{experts, experts_and_product, fp8, grid, mx, mx_parts, scale};
    }

    /// What Coral requires of an operator, proved once for every one that states its lengths and a
    /// formula, and two such operators. Feature `ops-shaped`.
    #[cfg(feature = "ops-shaped")]
    pub mod shaped {
        pub use coral_op_shaped::{cut_gated_silu, rms_scale, shaped};
    }

    /// The operators of attention over the last tokens and over blocks of tokens. Feature
    /// `ops-sparse-attention`.
    #[cfg(feature = "ops-sparse-attention")]
    pub mod sparse_attention {
        pub use coral_op_sparse_attention::{attend, entry};
    }
}

/// The proved prefix cache, for a session: a request goes on from the whole pages of its beginning
/// that an earlier request filled, and from no others. Name [`RadixCache`](policies::RadixCache)
/// where `coral::author::session::NoReuse` stands. Feature `policy-prefix-cache`.
#[cfg(feature = "policy-prefix-cache")]
pub mod policies {
    pub use coral_policy_prefix_cache::{RadixCache, RadixConfig};
}

/// **A law's promise holds only for code that Verus checked; an unchecked law can make a false
/// rewrite pass.**
///
/// The laws here are checked: each accepts a split of an operator over several GPUs only when the
/// parts together compute what the whole operator computes. A checker takes them as a list.
pub mod rewrites {
    /// The splits of DeepSeek-V4, as the lists that a library names. Feature `rewrite-deepseek4`.
    #[cfg(feature = "rewrite-deepseek4")]
    pub mod deepseek4 {
        pub use coral_rewrite_deepseek4::lists::{V4Held, V4Laws, V4Operators};
    }

    /// The splits of a decoder model's operators. Feature `rewrite-dense`.
    #[cfg(feature = "rewrite-dense")]
    pub mod dense {
        pub use coral_rewrite_dense::partition::law::Partition;
        pub use coral_rewrite_dense::partition::laws::PartitionLaws;
        pub use coral_rewrite_dense::partition::section_law::SectionPartition;
    }

    /// The split of a mixture of experts, each expert whole on one GPU. Feature `rewrite-experts`.
    #[cfg(feature = "rewrite-experts")]
    pub mod experts {
        pub use coral_rewrite_experts::law::PartitionExperts;
    }

    /// The splits of the operators that round to FP8 and FP4. Feature `rewrite-quant`.
    #[cfg(feature = "rewrite-quant")]
    pub mod quant {
        pub use coral_rewrite_quant::experts_and_product::PartitionExpertsAndProduct;
        pub use coral_rewrite_quant::experts_law::PartitionRoundedExperts;
        pub use coral_rewrite_quant::fp8::{WithFp8Partition, WithFp8Positions, WithFp8Quantizer};
        pub use coral_rewrite_quant::law::PartitionQuant;
    }
}

/// The number formats of a model's tensors, as the lists that a library names. Feature
/// `format-tensor`, which `rewrite-quant` and `rewrite-deepseek4` turn on.
#[cfg(feature = "format-tensor")]
pub mod formats {
    pub use coral_format_tensor::lists::{DenseCodecs, WithFp4ExpertCodecs, WithFp8Codecs};
}

/// **Safe Rust can break memory here: a kernel that is launched with a wrong address writes there,
/// and no call that launches one is `unsafe`.**
///
/// A driver is trusted, not proved. CUDA's opens only libraries whose bytes you pinned. HIP's
/// opens pinned ones, or the system's when none were. What a kernel does with its arguments is
/// your word.
///
/// The vendor's libraries are opened while the program runs, so building needs no GPU and none of
/// them. Without one, opening a device returns an error.
pub mod drivers {
    /// NVIDIA GPUs, by CUDA. Feature `driver-cuda`.
    #[cfg(feature = "driver-cuda")]
    pub mod cuda {
        pub use coral_driver_cuda::{
            ClusterReq, CudaClosure, DeviceBuffer, DeviceFacts, DeviceMemory, DriverBuild,
            DriverRuntime, EdgeInfo, EdgeType, EventHandle, FfiErr, GraphHandle, Idle, KernelArgs,
            KernelHandle, LiveCudaFfi, MappedHostAlloc, NodeInfo, NodeKind, PinnedBytes, RawAddr,
            TakenCopy, Teardown, VendorError,
        };
    }

    /// AMD GPUs, by HIP. Feature `driver-hip`.
    #[cfg(feature = "driver-hip")]
    pub mod hip {
        pub use coral_driver_hip::{
            ClusterReq, DeviceBuffer, DeviceFacts, DeviceMemory, DriverRuntime, EdgeInfo, EdgeType,
            EventHandle, FfiErr, GraphHandle, Idle, KernelArgs, KernelHandle, LiveHipFfi,
            MappedHostAlloc, NodeInfo, NodeKind, PinnedBytes, RawAddr, RocmClosure, TakenCopy,
            Teardown, VendorError,
        };
    }
}
