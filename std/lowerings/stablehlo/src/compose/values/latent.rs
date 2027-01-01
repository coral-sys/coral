//! Pools of latents: the attention over them, and the store of a row's latent and turned key. The
//! numbers of a position that no view names, its padding, are neither read nor stored.
use super::super::pool::{Ends, SeenRun};
use super::super::unit::{Reads, Stores};
use super::{OperatorInput, Program};
use crate::emit::latent::{attend, dealt, keep, LatentAsks};
use crate::ir::Val;
use crate::why::EmitError;
use coral_plan_schema::data::OperandWire;
use coral_plan_schema::ids::BufferIxWire;

/// The runs are a latent of `latent` numbers from a position's first on, and the `rope` numbers of
/// the key right behind it.
fn are_latent_and_key(runs: [SeenRun; 2], [latent, rope]: [u64; 2]) -> bool {
    runs == [(0, latent), (latent, rope)]
}

impl Program<'_> {
    /// Whether the pages of a pool are dealt to the chips, of which each has as many.
    fn is_dealt(&self, pool: BufferIxWire) -> Result<bool, EmitError> {
        let parts = self.unit.pool_arrays(pool).len() as u64;
        if parts != 1 && parts != self.mesh.chips {
            let other = "a pool in another number of parts than there are chips";
            return Err(self.unit.view(pool)(other));
        }
        Ok(parts > 1)
    }

    /// The pool that an operand of an attention reads, and the run of its positions.
    fn run_read(&self, o: &OperandWire) -> Option<(BufferIxWire, SeenRun)> {
        let (OperandWire::Input(port) | OperandWire::Extended { init: port, .. }) = o else {
            return None;
        };
        let port = (*self.ranks.ports.get(*port as usize)?)?;
        match &self.said.reads[port] {
            Reads::Pool { buffer, run, .. } => Some((*buffer, *run)),
            _ => None,
        }
    }

    /// `coral/mla-attend-latent` for each row, over the latents and the turned keys of one pool.
    pub(super) fn attention_over_latents(
        &mut self,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let other =
            "an attention over something other than the latents and turned keys of one pool";
        let other = || unit.no(other);
        let ([stays, turned, weight, latents, keys], &[_, heads, nope, rope, latent, value, ..]) =
            (args, words)
        else {
            return Err(other());
        };
        let (Some((pool, first)), Some((_, second))) =
            (self.run_read(latents), self.run_read(keys))
        else {
            return Err(other());
        };
        let is_dealt = self.is_dealt(pool)?;
        if !are_latent_and_key([first, second], [latent, rope]) {
            return Err(other());
        }
        let queries = [self.each(stays)?, self.each(turned)?];
        let mut weight = self.value(weight)?;
        let rows = nope.checked_add(value).and_then(|n| n.checked_mul(heads));
        self.as_matrix(&mut weight, [rows.ok_or_else(other)?, latent])?;
        let asked = self.asked_pool([latents, keys])?;
        if asked.1.window.is_some() {
            return Err(unit.no("an attention over latents that sees a window alone"));
        }
        if matches!(asked.2, Ends::OfItsGroup { .. }) {
            return Err(unit.no("an attention over latents whose rows see their picture"));
        }
        let over = self.over_a_pool(asked)?;
        let OperatorInput::Flat(weight) = weight else {
            return Err(unit.no("an attention over latents with a weight for each row"));
        };
        let [stays, turned] = queries;
        let asks = LatentAsks {
            stays,
            turned,
            weight,
        };
        let made = if is_dealt {
            dealt::attend(&mut self.b, words, asks, over, self.calls)?
        } else {
            attend(&mut self.b, words, asks, over, self.calls)?
        };
        Ok(OperatorInput::Rows(made))
    }

    /// The pool of buffer `buffer`, into which `stores` go, with each row's latent and key at the
    /// row's slot. `once`: as [`keep`] has it.
    pub(super) fn keep_latents(
        &mut self,
        buffer: BufferIxWire,
        stores: &Stores,
        pool: Val,
        slots: Val,
        rows: [Val; 2],
        once: bool,
    ) -> Result<Val, EmitError> {
        let unit = self.unit;
        let wide = rows.map(|x| self.b.shape(x).get(1).copied().unwrap_or(0));
        let as_said =
            matches!(stores, Stores::Pool { runs, .. } if are_latent_and_key(*runs, wide));
        if !as_said {
            return Err(unit.view(buffer)(
                "no store of each row's latent and, right behind it, its turned key",
            ));
        }
        let [latents, keys] = rows;
        let to = if self.is_dealt(buffer)? {
            dealt::keep_own
        } else {
            keep
        };
        to(&mut self.b, pool, slots, latents, keys, once)
    }
}
