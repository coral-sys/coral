//! **A batch keeps to the lists of rows of its plan** ([`RowListsWire`]). The policy deals a batch
//! out by the plans' sizes and knows no groups, so what it dealt is cut to them here.
use super::BatchScheduler;
use crate::BatchExecutor;
use coral_runtime_requests::RowListsWire;
use coral_server_scheduling_policy::active_requests::{check_row_lists, keep_to_groups, RequestAsk};
use coral_server_scheduling_policy::Knobs;

impl<S: BatchExecutor> BatchScheduler<S> {
    /// From now on deals out no more prompt tokens than the groups of a plan hold: what would need
    /// one group more waits for the next batch. `of` has the lists by plan, as the session says
    /// them.
    ///
    /// # Errors
    /// Lists by which somebody could wait for ever ([`check_row_lists`]), or beside speculative
    /// decoding: draft tokens are dealt out behind the rows, and nobody counts groups for them.
    pub(super) fn go_by(&mut self, of: Vec<Option<RowListsWire>>) -> Result<(), String> {
        for (q, (plan, lists)) in self.plans.iter().zip(&of).enumerate() {
            let (Some(p), Some(l)) = (plan, lists) else {
                continue;
            };
            check_row_lists(l, p.max_steps).map_err(|why| format!("plan {q}: {why}"))?;
            if self.passes.is_some() || p.max_proposed_tokens > 0 {
                return Err(format!(
                    "plan {q} works in groups of rows, and nobody counts groups for draft tokens"
                ));
            }
        }
        self.row_lists = of;
        Ok(())
    }
}

/// Cuts `dealt`, a batch of `plan`, to the groups that `of` has for that plan.
pub(super) fn keep_to<'a>(
    of: &[Option<RowListsWire>],
    plan: Option<u32>,
    dealt: &mut [u32],
    request: impl Fn(usize) -> RequestAsk<'a>,
    k: Knobs,
) {
    if let Some(l) = plan.and_then(|p| *of.get(p as usize)?) {
        keep_to_groups(&l, dealt, request, k);
    }
}
