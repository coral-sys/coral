//! The index newtypes of the plan data: every index a builder writes is one of these, never a bare
//! `u64`.

/// Copy of `NodeIx`: a reference graph node: index of `GraphWire::nodes`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct NodeIxWire(pub u64);

/// Copy of `UnitIx`: a plan unit: index of `PlanWire::units`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnitIxWire(pub u64);

/// Copy of `BufferIx`: a frame buffer: index of `FrameWire::buffers`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct BufferIxWire(pub u64);

/// Copy of `ContractIx`: a contract: index of `DeploymentWire::contracts`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ContractIxWire(pub u64);

/// Copy of `ParamIx`: an integer parameter: index of `FrameWire::params`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct ParamIxWire(pub u64);

/// Copy of `StreamIx`: a device stream of a plan (`< PlanWire::streams`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StreamIxWire(pub u64);
