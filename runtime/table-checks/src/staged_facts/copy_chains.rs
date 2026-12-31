//! What a plan's copies say of its tables, found once for all who ask while the plan is opened: the
//! pairs of words that the copies make equal, the one listing of the plan's events, and the chains
//! of copies found so far. A listing walks every event of the plan and is made for the first
//! question about a writer; each question after it only looks through the list.
use super::record_open::{find_chain, plan_pairs, PlanPlacesFault, UploadChain};
use coral_plan_analysis::event_tiles::EventTiles;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_verifier::only_upload::{find_one_writer, list_plan_events};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::record_open::{chain_ok, pair_in},
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_verifier::only_upload::never_written,
    coral_spec::execution::memory::BufferId,
    coral_spec::execution::run::staged_tables::only_upload_writes,
};

verus! {

/// What the copies of one plan say, as far as somebody asked.
pub struct CopyChains {
    /// The pairs of words that the plan's copies make equal.
    pairs: Vec<(BufferIx, BufferIx, i64)>,
    /// The memory tiles of each event of the plan, once somebody asked who writes a buffer.
    listed: Option<EventTiles>,
    /// The chains found so far.
    chains: Vec<UploadChain>,
}

impl CopyChains {
    /// Each pair, each chain and the listing belong to plan `q`.
    pub closed spec fn of(self, d: DeploymentData, q: int) -> bool {
        &&& forall|k: int|
            0 <= k < self.pairs@.len() ==> #[trigger] pair_in(
                d,
                q,
                self.pairs@[k].0,
                self.pairs@[k].1,
                self.pairs@[k].2 as int,
            )
        &&& self.listed matches Some(t) ==> t.are_of(d.plans@[q], d.contracts@)
        &&& forall|i: int|
            0 <= i < self.chains@.len() ==> #[trigger] chain_ok(d, q, self.chains@[i])
    }

    /// The pairs of plan `q`, before anybody asked for a writer or a chain.
    pub fn of_plan(d: &DeploymentData, q: usize) -> (r: Self)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
        ensures
            r.of(*d, q as int),
    {
        CopyChains { pairs: plan_pairs(d, q), listed: None, chains: Vec::new() }
    }

    /// The pairs of words that the plan's copies make equal.
    pub fn pairs(&self) -> &[(BufferIx, BufferIx, i64)] {
        self.pairs.as_slice()
    }

    /// Lists the plan's events, if nobody did yet. `Err`: one of them cannot be listed.
    fn list(&mut self, d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<
        (),
        PlanPlacesFault,
    >)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
            old(self).of(*d, q as int),
        ensures
            final(self).of(*d, q as int),
            r is Ok ==> final(self).listed is Some,
    {
        if self.listed.is_none() {
            match list_plan_events(d, q, 0, steps) {
                Ok(t) => self.listed = Some(t),
                Err(_) => return Err(PlanPlacesFault::Writers),
            }
        }
        Ok(())
    }

    /// **The one event of plan `q` that writes buffer `b`**, or `None` if no event writes it
    /// (`find_one_writer`). `Err`: two events write it, or the plan's events cannot be listed.
    pub fn one_writer(&mut self, d: &DeploymentData, q: usize, b: usize, steps: &mut u64) -> (r:
        Result<Option<(usize, usize)>, PlanPlacesFault>)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
            old(self).of(*d, q as int),
        ensures
            final(self).of(*d, q as int),
            r matches Ok(Some((u0, j0))) ==> only_upload_writes(
                d.den(),
                q as nat,
                u0 as int,
                j0 as int,
                BufferId(b as nat),
            ),
            r matches Ok(Some((u0, j0))) ==> u0 < d.plans@[q as int].units@.len(),
            r matches Ok(None) ==> never_written(d.den(), q as nat, BufferId(b as nat)),
    {
        self.list(d, q, steps)?;
        let Some(listed) = &self.listed else {
            return Err(PlanPlacesFault::Writers);
        };
        match find_one_writer(d, q, b, listed, steps) {
            Ok(w) => Ok(w),
            Err(_) => Err(PlanPlacesFault::Writers),
        }
    }

    /// **The chain of copies from an inbox to device block `dev`** (`find_chain`), searched for
    /// once: every cache fact of one GPU names the same block.
    pub fn chain(&mut self, d: &DeploymentData, q: usize, dev: BufferIx, steps: &mut u64) -> (r:
        Result<UploadChain, PlanPlacesFault>)
        requires
            input_bounds_ok(*d) && q < d.plans@.len(),
            old(self).of(*d, q as int),
        ensures
            final(self).of(*d, q as int),
            r matches Ok(c) ==> c.dev == dev && chain_ok(*d, q as int, c),
    {
        let mut i: usize = 0;
        while i < self.chains.len()
            invariant
                self.of(*d, q as int),
                i <= self.chains@.len(),
            decreases self.chains@.len() - i,
        {
            if self.chains[i].dev.0 == dev.0 {
                return Ok(self.chains[i]);
            }
            i += 1;
        }
        self.list(d, q, steps)?;
        let Some(listed) = &self.listed else {
            return Err(PlanPlacesFault::Writers);
        };
        let c = find_chain(d, q, self.pairs.as_slice(), dev, listed, steps)?;
        let ghost had = self.chains@;
        self.chains.push(c);
        assert(forall|k: int| 0 <= k < had.len() ==> #[trigger] self.chains@[k] == had[k]);
        Ok(c)
    }
}

} // verus!
