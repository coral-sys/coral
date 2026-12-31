//! **What Verus knows of the types of a startup**: one line for each type of `coral-plan-schema`
//! that this crate makes or a contract here names; `coral-runtime-executor` has those of
//! `coral-runtime-requests`. In this form Verus reads the type's own public fields, so a line
//! states nothing and nothing is believed. Only such lines stand in this file, and no other file of
//! the crate has one (lint `tcb-type-specs`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(dead_code, reason = "type specifications, read by Verus only")
)]
use coral_plan_schema::open::{
    HostCacheSizesWire, HostPieceWire, OpenRefusedWire, SessionConfig, SiteWire, StoreConfigWire,
    TableConfigWire,
};
use vstd::prelude::*;

verus! {

#[verifier::external_type_specification]
pub struct ExHostPieceWire(HostPieceWire);

#[verifier::external_type_specification]
pub struct ExSiteWire(SiteWire);

#[verifier::external_type_specification]
pub struct ExSessionConfig(SessionConfig);

#[verifier::external_type_specification]
pub struct ExHostCacheSizesWire(HostCacheSizesWire);

#[verifier::external_type_specification]
pub struct ExStoreConfigWire(StoreConfigWire);

#[verifier::external_type_specification]
pub struct ExTableConfigWire(TableConfigWire);

#[verifier::external_type_specification]
pub struct ExOpenRefusedWire(OpenRefusedWire);

} // verus!
