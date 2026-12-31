//! **A plan's events for a caller that has checked nothing**: `plan_work` takes any deployment and
//! any plan index. It checks what `read_unit_of` and `events_of` require of their caller, and
//! refuses by name. The session needs neither check: its deployment is verified, and it takes the
//! host reads from the host units it opened.
//!
//! Its caller is the premise checker, a test crate that Verus does not check: a check written there
//! would prove nothing, so it stands here.
#[cfg(verus_keep_ghost)]
use super::events_match;
use super::{events_of, PlanEvents};
use crate::host_units::{PlanRead, HostReadContent};
use coral_plan_ir::bounds::check_input_bounds;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_devices::host_reads::{block_read_of, read_unit_of};
use coral_plan_dataflow::proposals::proposes_x;
use vstd::prelude::*;

pub use refused::WorkRefused;

mod refused {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::EventsRefused;
    use coral_plan_ir::refusal::Refusal;
    use vstd::prelude::*;

    verus! {

/// Why `plan_work` lists no events.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum WorkRefused {
    /// The deployment has no plan of this index.
    NoPlan,
    /// An index or a count of the deployment is out of range (`check_input_bounds`).
    Bounds(Box<Refusal>),
    /// The plan's units give no events (`events_of`).
    Events(EventsRefused),
}

} // verus!
}

verus! {

/// The host's reads of plan `q`, those of exit facts and, if the plan only proposes, those of
/// blocks, and the plan's events with these reads.
pub fn plan_work(d: &DeploymentData, q: usize) -> (r: Result<
    (Vec<PlanRead>, PlanEvents),
    WorkRefused,
>)
    ensures
        r matches Ok((reads, list)) ==> q < d.plans@.len() && events_match(
            *d,
            q as int,
            reads@,
            list.events@,
        ),
{
    if q >= d.plans.len() {
        return Err(WorkRefused::NoPlan);
    }
    let mut steps: u64 = 0;
    if let Err(e) = check_input_bounds(d, &mut steps) {
        return Err(WorkRefused::Bounds(Box::new(e)));
    }
    let exit = &d.plans[q].exit;
    let mut reads: Vec<PlanRead> = Vec::new();
    let mut x: usize = 0;
    while x < exit.len()
        invariant
            *exit == d.plans@[q as int].exit,
            input_bounds_ok(*d),
            q < d.plans@.len(),
        decreases exit@.len() - x,
    {
        if let AssertData::Stores { view, .. } = &exit[x] {
            if let Some((u, _)) = read_unit_of(d, q, view, &mut steps) {
                reads.push((u, HostReadContent::Fact(x)));
            }
        }
        x += 1;
    }
    if proposes_x(d, q, &mut steps) {
        let n = d.plans[q].units.len();
        let mut u: usize = 0;
        while u < n
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                n == d.plans@[q as int].units@.len(),
            decreases n - u,
        {
            if block_read_of(d, q, u, &mut steps).is_some() {
                reads.push((u, HostReadContent::Bytes));
            }
            u += 1;
        }
    }
    match events_of(d, q, reads.as_slice()) {
        Ok(list) => Ok((reads, list)),
        Err(e) => Err(WorkRefused::Events(e)),
    }
}

} // verus!
