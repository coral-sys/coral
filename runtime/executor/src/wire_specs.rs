//! **What Verus knows of the wire types**: one line for each type of `coral-runtime-requests` that
//! a contract here, or over this crate, names. In this form Verus reads the type's own public
//! fields, so a line states nothing and nothing is believed. Only such lines stand in this file,
//! and no other file of the crate has one (lint `tcb-type-specs`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(dead_code, reason = "type specifications, read by Verus only")
)]
use coral_runtime_requests::{
    AcceptedInvocation, AdmittedRequestWire, AdmittedWire, AuxiliaryInputKind,
    BatchedRequestResultWire, BatchIndex, CallErrWire, ChunkWire, DeliveredWire, DeviceFaultWire,
    EndWire, InvocationIdWire, FaultKindWire, FaultOriginWire, FaultWire, IntKind, ModelInfo,
    NamedTensorWire, BatchRefusedWire, PageEndWire, PassPositionsWire, PassRunWire, PassStageWire,
    PassValue, PassWire, ReadbackId, ReadoutIdWire, ReqIdWire, RequestSlot, RequestWire,
    RowListsWire, RowSteps, RuleInfo, ServerEndReason, StatesKept, StepIdWire, StepSchemaWire,
    StoreIdWire, StoreSchema, StreamItemWire, SubmitErrorWire, TensorCodecWire, TensorDataWire,
    WaitingClient, CallRefusalWire,
};
use vstd::prelude::*;

verus! {

#[verifier::external_type_specification]
pub struct ExIntKind(IntKind);

#[verifier::external_type_specification]
pub struct ExTensorCodecWire(TensorCodecWire);

#[verifier::external_type_specification]
pub struct ExTensorDataWire(TensorDataWire);

#[verifier::external_type_specification]
pub struct ExNamedTensorWire(NamedTensorWire);

#[verifier::external_type_specification]
pub struct ExRequestWire(RequestWire);

#[verifier::external_type_specification]
pub struct ExChunkWire(ChunkWire);

#[verifier::external_type_specification]
pub struct ExEndWire(EndWire);

#[verifier::external_type_specification]
pub struct ExFaultWire(FaultWire);

#[verifier::external_type_specification]
pub struct ExDeviceFaultWire(DeviceFaultWire);

#[verifier::external_type_specification]
pub struct ExFaultKindWire(FaultKindWire);

#[verifier::external_type_specification]
pub struct ExFaultOriginWire(FaultOriginWire);

#[verifier::external_type_specification]
pub struct ExStreamItemWire(StreamItemWire);

/// Why the values of a request do not fit.
#[verifier::external_type_specification]
pub struct ExAuxiliaryInputWhyWire(coral_runtime_requests::AuxiliaryInputRefusalWire);

#[verifier::external_type_specification]
pub struct ExSubmitErrorWire(SubmitErrorWire);

#[verifier::external_type_specification]
pub struct ExStepIdWire(StepIdWire);

#[verifier::external_type_specification]
pub struct ExReadbackId(ReadbackId);

#[verifier::external_type_specification]
pub struct ExReadoutIdWire(ReadoutIdWire);

#[verifier::external_type_specification]
pub struct ExInvocationIdWire(InvocationIdWire);

#[verifier::external_type_specification]
pub struct ExAuxiliaryInputKind(AuxiliaryInputKind);

#[verifier::external_type_specification]
pub struct ExStoreIdWire(StoreIdWire);

#[verifier::external_type_specification]
pub struct ExReqIdWire(ReqIdWire);

#[verifier::external_type_specification]
pub struct ExRequestSlot(RequestSlot);

#[verifier::external_type_specification]
pub struct ExWaitingClient(WaitingClient);

#[verifier::external_type_specification]
pub struct ExBatchIndex(BatchIndex);

#[verifier::external_type_specification]
pub struct ExPassWire(PassWire);

#[verifier::external_type_specification]
pub struct ExPassRunWire(PassRunWire);

#[verifier::external_type_specification]
pub struct ExPassWord(PassValue);

#[verifier::external_type_specification]
pub struct ExPassStageWire(PassStageWire);

#[verifier::external_type_specification]
pub struct ExPassPositionsWire(PassPositionsWire);

#[verifier::external_type_specification]
pub struct ExShellEnd(ServerEndReason);

#[verifier::external_type_specification]
pub struct ExRowSteps(RowSteps);

#[verifier::external_type_specification]
pub struct ExAcceptedInvocation(AcceptedInvocation);

#[verifier::external_type_specification]
pub struct ExBatchedRequestResultWire(BatchedRequestResultWire);

#[verifier::external_type_specification]
pub struct ExNoGoWire(BatchRefusedWire);

#[verifier::external_type_specification]
pub struct ExPageEndWire(PageEndWire);

#[verifier::external_type_specification]
pub struct ExAdmittedRequestWire(AdmittedRequestWire);

#[verifier::external_type_specification]
pub struct ExAdmittedWire(AdmittedWire);

#[verifier::external_type_specification]
pub struct ExDeliveredWire(DeliveredWire);

#[verifier::external_type_specification]
pub struct ExStoreUnits(StoreSchema);

#[verifier::external_type_specification]
pub struct ExStatesKept(StatesKept);

#[verifier::external_type_specification]
pub struct ExStepShape(StepSchemaWire);

#[verifier::external_type_specification]
pub struct ExRowLists(RowListsWire);

#[verifier::external_type_specification]
pub struct ExWhyWire(CallRefusalWire);

#[verifier::external_type_specification]
pub struct ExCallErrWire(CallErrWire);

#[verifier::external_type_specification]
pub struct ExRuleInfo(RuleInfo);

#[verifier::external_type_specification]
pub struct ExModelInfo(ModelInfo);

} // verus!
