//! **A step in which nobody draws.** A launch may ask that every live request's temperature is 0.
//! The token of `coral/sample` is then the first of the largest logits, whatever the other settings
//! are, and the program finds that alone. A launch that does not ask for it has the whole sampler.
use super::super::dense::Stands;
use super::super::unit::{Reads, Source};
use super::super::view::{sum, word};
use super::super::facts::fact_form;
use super::Program;
use crate::emit::{dense, OperatorInput};
use crate::why::EmitError;
use coral_plan_schema::data::{AssertWire, OperandWire, VarWire, WordKindWire};

impl Program<'_> {
    /// The tokens of a sampler with these words, logits and settings, if the launch asks every live
    /// row for temperature 0. The logits are the whole rows (`parts` is 1), or this chip's part of
    /// them, of `parts` chips. The first chip's tokens go to all, as with every choice.
    pub(super) fn greedy(
        &mut self,
        words: &[u64],
        [logits, settings]: [&OperandWire; 2],
        parts: u64,
    ) -> Result<Option<OperatorInput>, EmitError> {
        let &[vocab] = words else {
            return Ok(None);
        };
        if !self.asks_for_temperature_0(settings)? {
            return Ok(None);
        }
        let logits = self.each(logits)?;
        let token = dense::greedy_for_all(&mut self.b, logits, parts, vocab)?;
        Ok(Some(OperatorInput::Rows(token)))
    }

    /// Whether the launch asks that word 0 of each live row of `settings` is 0: the f32 bits of its
    /// temperature.
    fn asks_for_temperature_0(&self, settings: &OperandWire) -> Result<bool, EmitError> {
        let unit = self.unit;
        let Source::Port(port) = unit.source(settings, self.body.len())? else {
            return Ok(false);
        };
        let own = self.ranks.ports[port].and_then(|own| self.said.reads.get(own));
        let Some(Reads::Numbers {
            buffer,
            at: Stands::Rows(at),
            ..
        }) = own
        else {
            return Ok(false);
        };
        let signed = |n: u64| i64::try_from(n).ok();
        let first = at
            .width
            .checked_mul(at.row)
            .and_then(|n| n.checked_add(at.first));
        let (Some(width), Some(first)) = (signed(at.width), first.and_then(signed)) else {
            return Ok(false);
        };
        let temperature = word(
            *buffer,
            WordKindWire::U32,
            first,
            &[(width, VarWire::Dim(0))],
        );
        // Not above 0, of a number that is none below it.
        let is_0 = AssertWire::AllHold {
            rank: 1,
            bounds: vec![unit.items().clone()],
            guards: vec![],
            conclusion: sum(0, &[], &[(-1, temperature)]),
        };
        let Ok(is_0) = fact_form(&is_0) else {
            return Ok(false);
        };
        let asked = unit.contract.relies_on.iter();
        Ok(asked.filter_map(|f| fact_form(f).ok()).any(|f| f == is_0))
    }
}
