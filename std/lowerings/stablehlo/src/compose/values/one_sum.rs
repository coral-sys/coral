//! **Two sums over the chips that are added to each other are one**: `add(sum of the parts a_r, sum
//! of the parts b_r)` is the sum of the parts `a_r + b_r`, so a row crosses the chips once. The
//! routed experts and a shared block without a gate are such two. It is done only where nothing
//! else reads either sum: another reader would need it by itself.
use super::super::groups::{Group, Groups};
use super::super::ranks::{Does, Ranks};
use super::super::unit::{Source, Unit};
use super::{Made, OperatorInput, Program};
use crate::emit::dense;
use crate::ir::{BinaryOperation, Element};
use crate::why::EmitError;
use coral_plan_schema::data::{BodyNodeWire, OperandWire};
use std::collections::BTreeSet;

/// The nodes that add two such sums, and the sums.
#[derive(Clone, Debug, Default)]
pub(super) struct OneSums {
    adds: BTreeSet<usize>,
    waiting: BTreeSet<usize>,
}

impl OneSums {
    /// Those of a unit's body.
    pub(super) fn of(unit: &Unit<'_>, ranks: &Ranks, groups: &Groups) -> OneSums {
        let body = &unit.contract.body;
        // The node that is written for an operand.
        let node = |o: &OperandWire, made: usize| match unit.source(o, made) {
            Ok(Source::Body(j)) => Some(ranks.same[j]),
            _ => None,
        };
        let is_sum = |j: usize| {
            ranks.nodes[j] == Does::Sum || matches!(groups.at.get(&j), Some(Group::Routed(_)))
        };
        // Whether every reader of node `j` is node `at`, or another chip's copy of it.
        let only_there = |j: usize, at: usize| {
            let reads = |k: usize, n: &BodyNodeWire| {
                let own = |o: &OperandWire| match o {
                    OperandWire::Carry { body, .. } | OperandWire::Extended { body, .. } => {
                        ranks.same.get(*body as usize) == Some(&j)
                    }
                    _ => node(o, k) == Some(j),
                };
                n.args.iter().any(own)
            };
            let mut readers = body.iter().enumerate().filter(|(k, n)| reads(*k, n));
            let stored = |o: &OperandWire| node(o, body.len()) == Some(j);
            readers.all(|(k, _)| ranks.same[k] == at)
                && !unit.contract.outputs.iter().any(|o| stored(&o.source))
        };
        let mut all = OneSums::default();
        for (at, n) in body.iter().enumerate() {
            let added = unit.policy.ops.get(n.op as usize);
            let written = ranks.nodes[at] == Does::Operator && ranks.everyones[at];
            let (true, true, [a, b]) = (
                written,
                added.is_some_and(|op| op.id == "coral/add"),
                &n.args[..],
            ) else {
                continue;
            };
            let (Some(a), Some(b)) = (node(a, at), node(b, at)) else {
                continue;
            };
            if a != b && [a, b].iter().all(|j| is_sum(*j) && only_there(*j, at)) {
                all.adds.insert(at);
                all.waiting.extend([a, b]);
            }
        }
        all
    }

    /// Whether node `at` adds two sums over the chips, whose parts wait for it.
    pub(super) fn of_two(&self, at: usize) -> bool {
        self.adds.contains(&at)
    }

    /// Whether node `at` is such a sum: each chip keeps its part.
    pub(super) fn waits(&self, at: usize) -> bool {
        self.waiting.contains(&at)
    }
}

impl Program<'_> {
    /// The sum over the chips of what each has of both operands of `node`: added in f32 on the
    /// chip, rounded, and then added over the chips in the node's own format.
    pub(super) fn one_sum(&mut self, node: &BodyNodeWire) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let op = unit.operator(node.op)?;
        let [length, 2, format] = op.attributes[..] else {
            return Err(unit.no("a sum of two with other words than it has"));
        };
        let mut parts = vec![];
        for o in &node.args {
            match self.source(o)? {
                Source::Body(j) => match self.body[j] {
                    Made::Part(x) => parts.push(self.b.convert(x, Element::F32)?),
                    _ => return Err(unit.no("a part of a sum that is not there")),
                },
                Source::Port(_) => return Err(unit.no("a part of a sum that is not there")),
            }
        }
        let own = self.b.binary(BinaryOperation::Add, parts[0], parts[1])?;
        let own = self.b.convert(own, dense::format("add", format)?)?;
        let sum = self.b.all_reduce(own, self.mesh.chips)?;
        let sum = self.b.barrier(sum)?;
        self.of_length(OperatorInput::Rows(sum), length)
    }
}
