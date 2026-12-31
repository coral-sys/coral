//! An optimizer from outside, and the check that makes its answers safe to use. [`propose`] is
//! ordinary Rust that nobody verifies: it reads a graph and writes a split of its matrix products.
//! [`adopt`] is verified: whatever a proposal holds, an adopted one keeps the values of the
//! caller's graph.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a refusal carries what a user reads"
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

mod optimizer;
pub mod same_model;

pub use optimizer::{propose, Unfit};

use coral_graph_verifier::model_graph::refuse_node;
use coral_graph_ir::data::{GraphData, OpKindData, PartUseData, RewriteData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::cert_den;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use coral_graph_ir::plugin::specs::{GraphSpecs, LibraryRefusal, SpecKind};
use coral_graph_ir::refusal::GraphRefusal;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::rewrites_keep_reference;
use external_graph::check;
#[cfg(verus_keep_ghost)]
use external_graph::Operators;
#[cfg(verus_keep_ghost)]
use same_model::*;
use vstd::prelude::*;

verus! {

/// What an optimizer wants done to a graph: rows to add behind those of the graph's tables, and a
/// rewrite for each node. It holds no graph, so it cannot name another one than the caller's.
pub struct Proposal {
    /// The operators to add. The first has the number behind the last of the caller's.
    pub ops: Vec<RegisteredSpec>,
    /// The kind of each operator in `ops`.
    pub kinds: Vec<OpKindData>,
    /// The splits.
    pub parts: Vec<PartUseData>,
    /// The law that says why each split in `parts` is true.
    pub laws: Vec<RegisteredSpec>,
    /// What becomes of each node.
    pub rewrites: Vec<RewriteData>,
}

/// The rows that say what the numbers of a graph name, owned: `ops[i]` is operator `i`, `laws[i]`
/// and `parts[i]` the laws that justify row `i` of the graph's two tables.
#[derive(Clone)]
pub struct RowTables {
    /// The operators.
    pub ops: Vec<RegisteredSpec>,
    /// The laws of the replacements.
    pub laws: Vec<RegisteredSpec>,
    /// The laws of the splits.
    pub parts: Vec<RegisteredSpec>,
}

impl RowTables {
    /// The rows, lent to a check.
    pub fn lent(&self) -> (r: GraphSpecs<'_>)
        ensures
            r.ops@ == self.ops@,
            r.laws@ == self.laws@,
            r.parts@ == self.parts@,
    {
        GraphSpecs {
            ops: self.ops.as_slice(),
            laws: self.laws.as_slice(),
            parts: self.parts.as_slice(),
        }
    }
}

/// The caller's graph with the rows of an adopted proposal, and its rewrites.
pub struct Optimized {
    /// The graph: the caller's nodes, with longer tables.
    pub graph: GraphData,
    /// What each operator and each split of `graph` is.
    pub policy: RowTables,
    /// What becomes of each node.
    pub rewrites: Vec<RewriteData>,
}

/// Every operator of the caller's graph has a row in the caller's own table. Without this a
/// proposal could say what a node without a meaning means.
fn check_tables(reference: &GraphData, policy: &RowTables) -> (r: Result<(), GraphRefusal>)
    ensures
        r is Ok ==> reference.kinds@.len() == policy.ops@.len(),
        r is Ok ==> forall|b: int|
            0 <= b < reference.nodes@.len() ==> (#[trigger] reference.nodes@[b]).op
                < policy.ops@.len(),
{
    let (rows, named) = (policy.ops.len(), reference.kinds.len());
    if rows != named {
        return Err(
            GraphRefusal::Library(
                LibraryRefusal::SpecCount { kind: SpecKind::Op, specs: rows, named },
            ),
        );
    }
    let mut b: usize = 0;
    while b < reference.nodes.len()
        invariant
            b <= reference.nodes@.len(),
            rows == policy.ops@.len(),
            forall|i: int| 0 <= i < b ==> (#[trigger] reference.nodes@[i]).op < rows,
        decreases reference.nodes@.len() - b,
    {
        let op = reference.nodes[b].op;
        if op >= rows as u64 {
            return Err(refuse_node("operation without a kind", Some(NodeIx(b as u64)), op));
        }
        b += 1;
    }
    Ok(())
}

/// Adds the rows of `proposal` to the caller's tables and checks its rewrites, with Coral's
/// operators and laws. **An adopted proposal keeps the values of the caller's graph, whoever made
/// it and whatever it holds**: the rewritten graph computes what the grown graph computes
/// (`rewrites_keep_reference`), and the grown graph is the caller's model (`same_model`) with the
/// caller's reference runs (`same_reference_runs`). A caller's graph with a node whose operator is
/// not in its own table is refused.
pub fn adopt(reference: GraphData, policy: RowTables, proposal: Proposal) -> (r: Result<
    Optimized,
    GraphRefusal,
>)
    ensures
        r matches Ok(o) ==> rewrites_keep_reference(
            operator_semantics_of::<Operators>(o.policy.ops@),
            o.graph.den(),
            cert_den(o.rewrites@),
        ),
        r matches Ok(o) ==> same_model(
            reference.den(),
            operator_semantics_of::<Operators>(policy.ops@),
            o.graph.den(),
            operator_semantics_of::<Operators>(o.policy.ops@),
        ),
        r matches Ok(o) ==> same_reference_runs(
            reference.den(),
            operator_semantics_of::<Operators>(policy.ops@),
            o.graph.den(),
            operator_semantics_of::<Operators>(o.policy.ops@),
        ),
        r matches Ok(o) ==> o.graph.kinds@ == reference.kinds@ + proposal.kinds@ && o.policy.ops@
            == policy.ops@ + proposal.ops@,
{
    check_tables(&reference, &policy)?;
    let ghost (was, ops, more) = (reference, policy.ops@, proposal.ops@);
    let rewrites = proposal.rewrites;
    let mut added_ops = proposal.ops;
    let mut added_kinds = proposal.kinds;
    let mut added_parts = proposal.parts;
    let mut added_laws = proposal.laws;
    let mut graph = reference;
    let mut policy = policy;
    graph.kinds.append(&mut added_kinds);
    graph.parts.append(&mut added_parts);
    policy.ops.append(&mut added_ops);
    policy.parts.append(&mut added_laws);
    check(&graph, rewrites.as_slice(), &policy.lent())?;
    proof {
        lemma_same_model(was, ops, graph, more);
        lemma_same_reference_runs(
            was.den(),
            operator_semantics_of::<Operators>(ops),
            graph.den(),
            operator_semantics_of::<Operators>(policy.ops@),
        );
    }
    Ok(Optimized { graph, policy, rewrites })
}

} // verus!
