//! **A declared contract as the check reads it, each launch on its own GPU's device**
//! ([`contract_on_devices`]). A card's text counts the GPUs of a contract from 0, and names no
//! device.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use crate::from_wire::*;
#[cfg(verus_keep_ghost)]
use crate::model_wire::same_list;
use coral_plan_ir::data::*;
use coral_plan_schema::data::*;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

/// The same launch, on the device that has the number of its rank; `w` names none (0).
pub closed spec fn launch_placed(w: LaunchWire, m: LaunchData) -> bool {
    w.device == 0 && same_launch(LaunchWire { device: w.rank, ..w }, m)
}

/// The same event (`same_event`), its launches on their devices.
pub closed spec fn event_placed(w: EventWire, m: EventData) -> bool {
    &&& same_list(w.launches@, m.launches@, |a: LaunchWire, b: LaunchData| launch_placed(a, b))
    &&& w.preds@ == m.preds@
    &&& same_list(w.reads@, m.reads@, |a: ViewWire, b: ViewData| same_view(a, b))
    &&& same_list(w.writes@, m.writes@, |a: ViewWire, b: ViewData| same_view(a, b))
    &&& same_list(w.int_pre@, m.int_pre@, |a: AssertWire, b: AssertData| same_assert(a, b))
    &&& same_list(w.int_post@, m.int_post@, |a: AssertWire, b: AssertData| same_assert(a, b))
}

/// **The same contract** (`same_contract`), its launches on their devices.
pub closed spec fn contract_placed(w: ContractWire, m: ContractData) -> bool {
    &&& same_list(w.events@, m.events@, |a: EventWire, b: EventData| event_placed(a, b))
    &&& same_affine(w.items, m.items)
    &&& same_list(w.inputs@, m.inputs@, |a: PortWire, b: PortData| same_port(a, b))
    &&& same_list(w.body@, m.body@, |a: BodyNodeWire, b: BodyNodeData| same_body_node(a, b))
    &&& same_list(w.outputs@, m.outputs@, |a: OutputWire, b: OutputData| same_output(a, b))
}

fn event_on_devices(w: EventWire) -> (r: Option<EventData>)
    ensures
        r matches Some(m) ==> event_placed(w, m),
{
    proof {
        reveal(same_event);
        reveal(same_list);
    }
    let EventWire { launches, preds, reads, writes, int_pre, int_post } = w;
    let mut placed: Vec<LaunchData> = Vec::with_capacity(launches.len());
    for l in it: launches
        invariant
            it.seq() == launches@,
            placed@.len() == it.index@,
            forall|i: int|
                0 <= i < placed@.len() ==> launch_placed(
                    #[trigger] launches@[i],
                    #[trigger] placed@[i],
                ),
    {
        if l.device != 0 {
            return None;
        }
        let rank = l.rank;
        placed.push(launch_on(l, rank));
    }
    // The rest of the event, by the reader of any.
    let rest = event_of(
        EventWire { launches: Vec::new(), preds, reads, writes, int_pre, int_post },
    );
    Some(EventData { launches: placed, ..rest })
}

/// **`w` as the check reads it, each launch on the device that has the number of its rank**, and
/// nothing else changed. `None` for a contract that names a device itself.
#[must_use]
pub fn contract_on_devices(w: ContractWire) -> (r: Option<ContractData>)
    ensures
        r matches Some(m) ==> contract_placed(w, m),
{
    proof {
        reveal(same_contract);
        reveal(same_list);
    }
    let ContractWire { events, items, inputs, body, outputs } = w;
    let mut placed: Vec<EventData> = Vec::with_capacity(events.len());
    for e in it: events
        invariant
            it.seq() == events@,
            placed@.len() == it.index@,
            forall|i: int|
                0 <= i < placed@.len() ==> event_placed(
                    #[trigger] events@[i],
                    #[trigger] placed@[i],
                ),
    {
        placed.push(event_on_devices(e)?);
    }
    let rest = contract_of(ContractWire { events: Vec::new(), items, inputs, body, outputs });
    Some(ContractData { events: placed, ..rest })
}

} // verus!
