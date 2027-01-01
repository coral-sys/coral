//! The plan, the reference model and the kernel catalog as plain data. The plan builders (models
//! and kernel libraries) write these types and depend on no checked crate; the checked crates
//! convert them into their own types.
//!
//! What every builder shares is here too: a model's graph while it is built, the choice of a
//! kernel, placing its contract, copies, the load step, a model's configuration, the pieces of a
//! read, and the rotary table.
//!
//! Nothing here is proved, and no proof relies on it. Every type is owned data with public fields,
//! all but [`binary::BinaryFormat`], and derived traits only: a hand-written `Drop`, `Clone` or
//! `PartialEq` would run plain code inside a checked call.
//!
//! Names: the copy of a checked type `FooData` is `FooWire`, and of `Foo` it is `FooWire` too. So
//! the whole plan is [`data::DeploymentWire`], and [`data::PlanWire`] is one of its record plans.
//! "As `x` of `FooData`" in a field's text means that the field stands for that one. The kernel
//! catalog's types and the reference model with its number formats stand for no checked type.
//!
//! # Where a planner starts
//!
//! - [`graph::ModelGraph`] builds the reference graph and its operation rows together.
//!   [`data::GraphWire`] is the graph inside a plan.
//! - [`data::DeploymentWire`] is the whole plan. [`data::PlanWire`] is one record plan in it.
//! - The certificate is [`data::DeploymentWire::cert`]: one [`data::RewriteWire`] for each node of
//!   the reference graph, saying how the plan rewrites that node.
//! - [`declared::DeclaredWire`] is a kernel's contract as its declaration gives it.
//!   [`kernel::KernelCatalogWire`] holds the kernels that a planner chooses from.
//!
//! # Example
//!
//! The sum of two inputs, on one host and one device. It shows how the types fit together. It has
//! no step rule, no kernel contract and no record plan, so it is not a plan that a server can run,
//! and nothing here checks it.
//!
//! ```
//! use coral_plan_schema::data::{
//!     DeploymentWire, DeviceKindWire, DeviceWire, GraphWire, HistoryWire, PolicyWire, RewriteWire, RegisteredSpecWire,
//!     StageWire,
//! };
//! use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
//!
//! // The reference graph: two inputs of 4 numbers each, and their sum.
//! let mut graph = ModelGraph::default();
//! let left = graph.op_index("coral/input", &[0], Kind::ClientInput)?;
//! let right = graph.op_index("coral/input", &[1], Kind::ClientInput)?;
//! // The words of `coral/add`: length, count of inputs, number format (1 is f32).
//! let add = graph.op_index("coral/add", &[4, 2, 1], Kind::Continuous)?;
//! let x = graph.node(left, &[], 4)?;
//! let y = graph.node(right, &[], 4)?;
//! let sum = graph.node(add, &[(x, Reach::Now), (y, Reach::Now)], 4)?;
//!
//! let reference_graph = GraphWire {
//!     nodes: graph.node_data(),
//!     kinds: graph.kinds(),
//!     laws: vec![],
//!     parts: vec![],
//!     stages: vec![StageWire { nodes: vec![x.0, y.0, sum.0], outputs: vec![sum.0] }],
//!     lens: graph.lens(),
//!     hist: HistoryWire { pad: None, padded: vec![] },
//! };
//! let plan = DeploymentWire {
//!     policy: PolicyWire {
//!         ops: graph.registered_specs(),
//!         codecs: vec![RegisteredSpecWire { id: "coral/f32".into(), attributes: vec![] }],
//!         decode: vec![],
//!         laws: vec![],
//!         parts: vec![],
//!     },
//!     devices: vec![
//!         DeviceWire { node: 0, kind: DeviceKindWire::Host, ordinal: 0 },
//!         DeviceWire { node: 0, kind: DeviceKindWire::Device { backend: "toy".into() }, ordinal: 0 },
//!     ],
//!     // Every node stays as it is.
//!     cert: vec![RewriteWire::Identity; reference_graph.nodes.len()],
//!     reference_graph,
//!     contracts: vec![],
//!     plans: vec![],
//! };
//!
//! assert_eq!(plan.cert.len(), plan.reference_graph.nodes.len());
//! assert_eq!(plan.policy.ops.len(), plan.reference_graph.kinds.len());
//! assert_eq!(plan.reference_graph.lens, [4, 4, 4]);
//! assert_eq!(plan.reference_graph.nodes[2].inputs[1].source.base, y);
//! # Ok::<(), String>(())
//! ```
#![forbid(unsafe_code)]

pub mod binary;
#[cfg(test)]
mod binary_tests;
pub mod borders;
pub mod config;
pub mod contract_data;
pub mod contract_entry;
#[cfg(test)]
mod contract_entry_tests;
pub mod contract_form;
#[cfg(test)]
mod contract_form_tests;
pub mod copy;
pub mod data;
pub mod declared;
#[cfg(test)]
mod declared_tests;
pub mod experts;
pub mod family;
#[cfg(test)]
mod family_tests;
mod fed;
pub mod graph;
pub mod halves;
pub mod ids;
pub mod kernel;
pub mod load;
pub mod model;
#[cfg(test)]
mod model_family_tests;
pub mod normal;
pub mod once;
#[cfg(test)]
mod once_tests;
pub mod open;
pub mod origin;
pub mod pieces;
pub mod place;
pub mod plan_numbers;
pub mod planned;
pub mod program;
pub mod read_config;
pub mod rope;
pub mod select;
pub mod sorted;
#[cfg(test)]
mod sorted_tests;
pub mod steps;
pub mod text_read;
pub mod token_step;
