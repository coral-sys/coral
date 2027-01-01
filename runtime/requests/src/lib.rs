//! coral-runtime-requests: the plain data that passes between the server's plain crates and the
//! checked engine. Every type is owned data with public fields and derived impls only, and names no
//! type of another crate, so a plain crate that builds one can break nothing: the engine checks
//! whatever it takes in.
//!
//! Where a checked crate has a type of the same name, the one here ends in `Wire`.
#![forbid(unsafe_code)]

mod call;
mod id;
mod output;
mod plan;
mod refusal;
mod request;
pub mod tensor;

pub use call::{
    AcceptedInvocation, AdmittedRequestWire, AdmittedWire, CallErrWire, DeliveredWire,
    BatchRefusedWire, PageEndWire, BatchedRequestResultWire, RowSteps, StatesKept, StepSchemaWire,
    StoreSchema,
};
pub use id::{
    AuxiliaryInputKind, BatchIndex, InvocationIdWire, ReadbackId, ReadoutIdWire, ReqIdWire,
    RequestSlot, StepIdWire, StoreIdWire, WaitingClient,
};
pub use output::{
    ChunkWire, DeviceFaultWire, EndWire, FaultKindWire, FaultOriginWire, FaultWire,
    ServerEndReason, StreamItemWire,
};
pub use plan::{
    PassPositionsWire, PassRunWire, PassStageWire, PassWire, PassValue, PlanLimits, RowListsWire,
    BEHIND_A_PAGE,
};
pub use refusal::{AuxiliaryInputRefusalWire, SubmitErrorWire, CallRefusalWire};
pub use request::{ModelInfo, RequestWire, RuleInfo};
pub use tensor::{IntKind, NamedTensorWire, TensorCodecWire, TensorDataWire};
