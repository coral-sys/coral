//! **A row's experts and their weights, given to all chips in one sum over them.** The chips weigh
//! their parts of the experts by the same bits, the first chip's, and take its experts. Written
//! node by node those are two sums, the second of what the first one gave. But the first chip's
//! experts are its own choice, so it can weigh that at once, and both go side by side. So does the
//! gate of the shared expert, where the plan has one for all chips.
use super::super::experts::GatedSum;
use super::super::ranks::Does;
use super::super::unit::Source;
use super::Program;
use crate::emit::{experts::choice::chosen_for_all, OperatorInput};
use crate::why::EmitError;
use coral_plan_schema::data::OperandWire;

const CHOICE: &str = "coral/expert-choice";
const WEIGHTS: &str = "coral/expert-weights";

impl Program<'_> {
    /// The value of the next node of the body, if it is a choice of experts that goes with its
    /// weights, or weights that came with their choice.
    pub(super) fn sent(
        &mut self,
        id: &str,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<Option<OperatorInput>, EmitError> {
        let at = self.body.len();
        if let Some(came) = self.came.remove(&at) {
            return Ok(Some(OperatorInput::Rows(came)));
        }
        let alone = !self.ranks.by_rank || !self.calls.sends_a_choice_with_its_weights();
        let (false, CHOICE, [scores]) = (alone, id, args) else {
            return Ok(None);
        };
        let Some(weighed) = self.weights_of(at, scores)? else {
            return Ok(None);
        };
        let scores = self.value(scores)?;
        let OperatorInput::Rows(_) = scores else {
            return Ok(None);
        };
        let (unit, rows) = (self.unit, self.said.rows);
        let by = unit.operator(unit.contract.body[weighed].op)?;
        let gated = self.gated_by(at)?;
        let gate = match &gated {
            Some(sum) => Some(self.gate_of(sum)?),
            None => None,
        };
        let words = (words, &by.attributes[..]);
        let all = chosen_for_all(&mut self.b, words, rows, scores, gate)?;
        self.came.insert(weighed, all.weights);
        if let (Some(sum), Some(gate)) = (gated, all.gate) {
            self.came.insert(sum.score, gate);
        }
        Ok(Some(OperatorInput::Rows(all.ids)))
    }

    /// The sum with a gate for all chips over the experts that node `at` chooses, if the row that
    /// the gate is made of is there by now.
    fn gated_by(&self, at: usize) -> Result<Option<GatedSum>, EmitError> {
        let last = self.unit.contract.body.len();
        for sum in &self.gated {
            let ids = self.unit.source(&sum.routed.ids, last)?;
            let there = |o: &OperandWire| -> Result<bool, EmitError> {
                Ok(match self.unit.source(o, last)? {
                    Source::Port(_) => true,
                    Source::Body(j) => self.ranks.same[j] < at,
                })
            };
            let chosen = matches!(ids, Source::Body(j) if self.ranks.same[j] == at);
            if chosen && there(&sum.routed.x)? && there(&sum.share)? {
                return Ok(Some(sum.clone()));
            }
        }
        Ok(None)
    }

    /// The node that weighs the experts that node `at` chooses by `scores`, by these same scores.
    /// The text has one, since every chip has its value.
    fn weights_of(&self, at: usize, scores: &OperandWire) -> Result<Option<usize>, EmitError> {
        let unit = self.unit;
        let body = &unit.contract.body;
        let named = |o: &OperandWire, at: usize| -> Result<Source, EmitError> {
            Ok(match unit.source(o, at)? {
                Source::Body(j) => Source::Body(self.ranks.same[j]),
                port => port,
            })
        };
        let by = named(scores, at)?;
        for (k, node) in body.iter().enumerate().skip(at + 1) {
            let (Does::Operator, true) = (self.ranks.nodes[k], self.ranks.everyones[k]) else {
                continue;
            };
            if let (WEIGHTS, [of, chosen]) = (&unit.operator(node.op)?.id[..], &node.args[..]) {
                if named(chosen, k)? == Source::Body(at) && named(of, k)? == by {
                    return Ok(Some(k));
                }
            }
        }
        Ok(None)
    }
}
