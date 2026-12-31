//! The plan data's index newtypes: every index a builder writes is one of these, never a bare
//! `u64`. One home for them (lint rule newtypes-at-home); a node of the graph is named by
//! `graph/ir`'s.
use vstd::prelude::*;

verus! {

/// A plan: index of `DeploymentData::plans`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlanIx(pub u64);

/// A plan unit: index of `PlanData::units`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnitIx(pub u64);

/// A frame buffer: index of `FrameData::buffers`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BufferIx(pub u64);

/// A contract: index of `DeploymentData::contracts`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ContractIx(pub u64);

/// An integer parameter: index of `FrameData::params`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParamIx(pub u64);

/// A device stream of a plan (`< PlanData::streams`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StreamIx(pub u64);

} // verus!
