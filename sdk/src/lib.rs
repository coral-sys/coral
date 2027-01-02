//! Build a model for Coral, plan it, and run it in a verified session.
//!
//! [`graph`], [`model`], [`plan`] and [`request`] hold plain data and proposals. Coral checks
//! what they say before it runs anything, so plain Rust can use them without harm. [`spec`] and
//! [`proof`] hold definitions and lemmas for proofs, and do nothing at run time. [`author`] is
//! for authors who run Verus.
//!
//! Every name is Coral's own item, not a copy.
#![forbid(unsafe_code)]

/// Build the graph of a reference model.
pub mod graph {
    pub use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
    pub use coral_plan_schema::ids::NodeIxWire;
}

/// Describe a model that gives one token a step: its graph, its weights and its configuration.
pub mod model {
    pub use coral_plan_schema::config::{
        reference_of, ConfigReader, ConfigValue, ModelError, ModelSpec,
    };
    pub use coral_plan_schema::data::RegisteredSpecWire;
    pub use coral_plan_schema::model::{
        CheckpointTensorWire, ModelWire, ReferenceModelWire, WeightSourceWire,
    };
    pub use coral_plan_schema::read_config::read_config;
    pub use coral_plan_schema::token_step::{
        elements, ops, slot, MadeTable, PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel,
        TokenStep, SETTINGS_WORDS,
    };
}

/// Make plans for a model from a catalog of kernels. A plan is a proposal: a session checks it
/// before it runs.
pub mod plan {
    pub use coral_plan_schema::planned::Placement;
    pub use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
    pub use coral_planner_lm::plan::one_card::{target, StepsKept};
    pub use coral_planner_lm::plan::{survey, PlanLayout, PlanRole};
    pub use coral_planner_lm::walk::order;

    /// What a planner is told of each kernel: which operators it covers, and its contract.
    pub mod catalog {
        pub use coral_plan_schema::data::{
            AffineWire, ArgWire, AssertWire, BindingWire, BodyNodeWire, CellWire, ContractWire,
            EventWire, FamilyWire, LaunchWire, LinearWire, NodeIdWire, OperandWire, OutputWire,
            PinWire, PolicyWire, PortWire, TargetWire, VarWire, ViewWire, WordKindWire, WordWire,
        };
        pub use coral_plan_schema::declared::OpModeWire;
        pub use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
        pub use coral_plan_schema::kernel::{
            BatchBucketListWire, BatchBucketWire, BufferRoleWire, BuiltWire, CodeImageWire,
            CoversWire, ItemFormWire, KernelBuild, KernelCatalogWire, KernelEntryWire, NeedWire,
            OpPatternWire, PartPatternWire, StepsWire, WordRuleWire,
        };
        pub use coral_plan_schema::origin::{DeclarationOriginWire, OriginPlaceWire};
    }
}

/// Ask a session for tokens and read its answer.
pub mod request {
    pub use coral_runtime_requests::tensor::{of_u32s, words};
    pub use coral_runtime_requests::{
        EndWire, NamedTensorWire, ReqIdWire, RequestWire, ServerEndReason, StreamItemWire,
    };
}

/// What a proof about Coral speaks of: a model's values, a run on a device and the claim about
/// the answers. Specifications have no form in plain Rust, so they come with their modules.
pub mod spec {
    pub use coral_spec::claim;
    pub use coral_spec::execution::{memory, run};
    pub use coral_spec::model::{eval, graph};
    pub use coral_spec::optimization::preservation;
    pub use coral_spec::serving::{request, session};
}

/// Lemmas about [`crate::spec`], and the mathematics that the meaning of an operator is written
/// with.
pub mod proof {
    pub use coral_real_axioms as real_functions;
    pub use coral_theorems::optimization::eval;

    /// Sums, matrices and real functions.
    pub mod math {
        pub use coral_math::{index, linalg, real, sum, vector};
    }
}

/// **The promises of these traits hold only for code that Verus checked; an unchecked
/// implementation can give wrong tokens.**
///
/// A kernel's contract and a device are also believed as their author states them. Verus does
/// not check the kernel's code or the hardware.
pub mod author {
    /// Write an operator, and choose the operators, number formats, step rule and kept state of
    /// a deployment.
    pub mod library {
        pub use coral_decode_rules::block::families::{BlockIds, BlockMarks, BlockPlaces, Unmask};
        pub use coral_decode_rules::block::ops as block_ops;
        pub use coral_decode_rules::block::BlockRefine;
        pub use coral_decode_rules::token::sample_one::SampleOne;
        pub use coral_format_tensor::numeric::{F32, I32, I64, U32};
        pub use coral_format_tensor::safetensors::Safetensors;
        pub use coral_graph_ir::{list, operator, operators};
        pub use coral_kernel_host::weights::{weight_kernels, WeightKernels};
        pub use coral_op_dense::activation::GatedSilu;
        pub use coral_op_dense::attention::Attend;
        pub use coral_op_dense::copy::{Lookup, RepeatSlice, Slice};
        pub use coral_op_dense::feed_token::FeedToken;
        pub use coral_op_dense::leaf::{ClientWord, Weight};
        pub use coral_op_dense::linear::{Add, Matmul};
        pub use coral_op_dense::norm::RmsNorm;
        pub use coral_op_dense::recurrent::conv::ConvShift;
        pub use coral_op_dense::recurrent::{conv, delta};
        pub use coral_op_dense::sample::Sample;
        pub use coral_op_dense::sections::SectionSlice;
        pub use coral_plan_dataflow::kept_states::KeptStates;
        pub use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
        pub use coral_plan_ir::plugin::kernels::NoKernels;
        pub use coral_plan_ir::plugin::Plugins;
        pub use coral_runtime_table_checks::session_library::SessionLibrary;
    }

    /// Apply the rules of a rewrite to a model's graph, and check that it still computes the same.
    pub mod rewrite {
        pub use coral_graph_ir::data;
        pub use coral_graph_ir::plugin::law;
        pub use coral_graph_ir::plugin::specs::{GraphSpecs, LibraryRefusal, SpecKind};
        pub use coral_graph_ir::refusal::GraphRefusal;
        pub use coral_graph_verifier::check_rewrites;
        pub use coral_plan_verifier::model_wire::model_of;
    }

    /// Bring a table of one's own into a step's block: columns with one word for each batch token,
    /// which the engine writes and a kernel's contract states facts of. Each such fact is judged
    /// on the finished block, and no contract may find a place by such a word.
    pub mod table {
        /// The trait, and what its words may hang on.
        pub use coral_plan_dataflow::block_table;
        pub use coral_plan_dataflow::block_table::{
            BlockTable, Column, CopiedPart, NoTable, OwnSteps, TablePlan,
        };
        pub use coral_plan_dataflow::plugin_words::{PLUGIN_INDEX, PLUGIN_READER};
        pub use coral_plan_dataflow::with_writers::WithTables;
        pub use coral_plan_ir::data::{AffineData, CellData, EventData, LinearData, ViewData};
        pub use coral_plan_ir::ids::BufferIx;
        pub use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::{
            PLUGIN_APART, PLUGIN_OUTSIDE, PLUGIN_ROWS,
        };
        pub use coral_spec::model::value::WordKindData;
    }

    /// Declare what a kernel reads, computes and requires.
    ///
    /// Pass `builders = ::coral::author::kernel::builders` first to both attributes. The code
    /// that they write names the builders, so the whole crate is here.
    pub mod kernel {
        pub use coral_graph_ir::data::RegisteredSpec;
        pub use coral_kernel_contract_forms::{kernel_contract, part};
        pub use coral_plan_contract_builders as builders;
        pub use coral_plan_ir::plugin::kernels::{
            DeclaredKernel, DeclaredOp, KernelDeclarations, OwnRead, OwnReadWhy, RoleData,
        };
        pub use coral_plan_schema::binary::{formats, Binary, BinaryCall, BinaryParam, BinaryParamKind};
        pub use coral_plan_verifier::from_wire::contract_of;
    }

    /// Give Coral a device whose calls run at once.
    ///
    /// `record_op`, `record_grant`, `record_saw` and `observe_done` write down what the device
    /// did. Coral believes each record, so call one only right after the work that it speaks of.
    pub mod device {
        pub use coral_plan_ir::data::{DeploymentData, LaunchData};
        pub use coral_runtime_plugin::plugin::arena::AllocPermit;
        pub use coral_runtime_plugin::plugin::backend::{
            DevRange, Device, DeviceMemory, DeviceStream, Drained, Fault, FaultKind, FaultOrigin,
            PackIn, Waits,
        };
        pub use coral_runtime_plugin::plugin::eager::{
            EagerBackend, EagerOpener, MarkPermit, MarkUnusable, NoComm, OpensEager,
        };
        pub use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
        pub use coral_runtime_plugin::plugin::held::{
            held_of, HoldsDone, HoldsSubmitted, SharesCompletion,
        };
        pub use coral_runtime_plugin::plugin::joined::{parts_refusal, JoinedCommunicators};
        pub use coral_runtime_plugin::plugin::open::{DeviceOpenRefused, RegisteredDevice};
        pub use coral_runtime_plugin::plugin::records::{BorrowedRecords, DeviceRecords};
        pub use coral_runtime_plugin::plugin::resolve::{resolve, ResolvedWord};
        pub use coral_runtime_plugin::plugin::target::{
            NamedDigest, NamedGroup, ServedTarget, TargetRefused,
        };
        pub use coral_runtime_submission::grants::record::record_grant;
        pub use coral_runtime_submission::grants::Grants;
        pub use coral_runtime_submission::in_flight::MaybeRunning;
        pub use coral_runtime_submission::tokens::{
            observe_done, record_op, record_saw, Captures, Log, Submitted,
        };
    }

    /// Open a session on a device and drive it with a scheduler.
    pub mod session {
        pub use coral_plan_schema::open::{
            OpenConfig, OpenRefusedWire, SessionConfig, StoreConfigWire, TableConfigWire,
            WeightBytes,
        };
        pub use coral_runtime_execution::NoReuse;
        pub use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
        pub use coral_runtime_requests::{PlanLimits, StatesKept};
        pub use coral_runtime_serving::{RequestStream, RunningSession, ServingSession};
        pub use coral_server_scheduling_policy::Knobs;
        pub use coral_server_worker::{BatchScheduler, Clients, Scheduler};
    }
}
