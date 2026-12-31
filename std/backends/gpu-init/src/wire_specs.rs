//! **What Verus knows of the types of a card's tables**: one line for each type of
//! `coral-plan-schema` that the judge of the tables reads. In this form Verus reads the type's own
//! public fields, so a line states nothing and nothing is believed. Only such lines stand in this
//! file, and no other file of the crate has one (lint `tcb-type-specs`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(dead_code, reason = "type specifications, read by Verus only")
)]
use coral_plan_schema::binary::{
    Binary, BinaryBarrier, BinaryCall, BinaryCollective, BinaryField, BinaryParam, BinaryParamKind,
    BinaryStruct, BinaryTensorElem, BinaryTensorMap, NamedBuilds,
};
use vstd::prelude::*;

verus! {

/// What `Binary` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinary(Binary);

/// What `NamedBuilds` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExNamedBuilds(NamedBuilds);

/// What `BinaryCall` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryCall(BinaryCall);

/// What `BinaryCollective` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryCollective(BinaryCollective);

/// What `BinaryBarrier` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryBarrier(BinaryBarrier);

/// What `BinaryParam` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryParam(BinaryParam);

/// What `BinaryParamKind` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryParamKind(BinaryParamKind);

/// What `BinaryTensorMap` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryTensorMap(BinaryTensorMap);

/// What `BinaryTensorElem` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryTensorElem(BinaryTensorElem);

/// What `BinaryField` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryField(BinaryField);

/// What `BinaryStruct` holds, for Verus.
#[verifier::external_type_specification]
pub struct ExBinaryStruct(BinaryStruct);

} // verus!
