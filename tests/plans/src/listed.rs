//! What the checks that go by each event's tiles are given: a start lists the events once and gives
//! the lists to all of them.
use coral_plan_analysis::event_tiles::{list_events, EventTiles};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::each_part::Sequential;
use std::sync::Arc;

/// The lists of the events of every plan of `d`; none at all if one plan has none, and the check
/// that is given them stops there.
pub fn lists_of(d: &DeploymentData) -> Arc<Vec<EventTiles>> {
    list_events(d, &Sequential, &mut 0).unwrap_or_default()
}
