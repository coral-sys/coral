//! Two events share a device (the core's `share_card`): one of them runs on it and the other may
//! touch it (a launch's device, or the peer of its one launch). A plan orders two events only when
//! they meet (`events_meet`), and an event that leaves a fact meets the one that asks it as soon as
//! they share a device, so the reaching check asks that of every integer fact's post source and its
//! consumer. Computed from the launches alone.
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_launch_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_graph_ir::steps::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{copy_peers_host, host_bytes_in_buffers};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::host_static::host_copies_meet;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::{apart_pair, event_at, lemma_events_meet_sym};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Event `e` may touch device `x` (`may_touch`), computed.
fn check_may_touch(e: &EventData, x: u64) -> (r: bool)
    ensures
        r ==> may_touch(e.den(), DeviceId(x as nat)),
{
    proof {
        lemma_event_den(*e);
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
        decreases e.launches@.len() - l,
    {
        if e.launches[l].device == x {
            proof {
                lemma_event_den(*e);
                lemma_launch_den(e.launches@[l as int]);
                assert(e.den().launches[l as int].device == DeviceId(x as nat));
            }
            return true;
        }
        l += 1;
    }
    if e.launches.len() == 1 {
        if let Some(p) = e.launches[0].peer {
            if p == x {
                proof {
                    lemma_launch_den(e.launches@[0]);
                    assert(e.den().launches[0] == e.launches@[0].den());
                }
                return true;
            }
        }
    }
    false
}

/// Some launch of `a` runs on a device `b` may touch.
fn check_one_event_reaches_other(a: &EventData, b: &EventData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> exists|x: DeviceId| launched_on(a.den(), x) && may_touch(b.den(), x),
{
    count(steps, add_steps(a.launches.len() as u64, 1));
    let mut l: usize = 0;
    while l < a.launches.len()
        invariant
            l <= a.launches@.len(),
        decreases a.launches@.len() - l,
    {
        let x = a.launches[l].device;
        if check_may_touch(b, x) {
            proof {
                lemma_event_den(*a);
                lemma_launch_den(a.launches@[l as int]);
                assert(a.den().launches[l as int].device == DeviceId(x as nat));
                assert(launched_on(a.den(), DeviceId(x as nat)));
            }
            return true;
        }
        l += 1;
    }
    false
}

/// **The two events share a device** (`share_card`), computed.
pub fn check_share_card(a: &EventData, b: &EventData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> share_card(a.den(), b.den()),
{
    proof {
        reveal(share_card);
    }
    check_one_event_reaches_other(a, b, steps) || check_one_event_reaches_other(b, a, steps)
}

/// The static facts under which a plan may leave two events that share no device without an order:
/// every event names only buffers on devices it may touch (`events_touch_own_devices`), every
/// copy's peer is a host and host bytes stay in their buffers (`check_host_static`), and no two
/// copies on two devices share a host allocation one writes (`check_host_copies_meet`).
// verus-lint: allow(no-new-open-spec): four named facts of earlier checks, which callers read as stated
pub open spec fn meet_facts(d: Deployment) -> bool {
    events_touch_own_devices(d) && copy_peers_host(d) && host_copies_meet(d)
        && host_bytes_in_buffers(d)
}

/// Meeting is symmetric.
pub proof fn lemma_meet_sym(f: ArgFrame, a: AtomicEvent, b: AtomicEvent)
    ensures
        events_meet(f, a, b) == events_meet(f, b, a),
{
    if events_meet(f, a, b) {
        lemma_events_meet_sym(f, a, b);
    }
    if events_meet(f, b, a) {
        lemma_events_meet_sym(f, b, a);
    }
}

/// Two events of plan `q` that share no device, under `meet_facts`, are the core's `apart_pair`.
pub proof fn lemma_apart_pair(d: Deployment, q: nat, at: (int, int), at2: (int, int))
    requires
        meet_facts(d),
        q < d.plans.len(),
        plan_event(d, q, at.0, at.1),
        plan_event(d, q, at2.0, at2.1),
        !share_card(contract_of(d, q, at.0).events[at.1], contract_of(d, q, at2.0).events[at2.1]),
    ensures
        apart_pair(d, q, at, at2),
{
    reveal(apart_pair);
    let qi = q as int;
    assert(contract_of(d, qi as nat, at.0) == contract_of(d, q, at.0));
    assert(contract_of(d, qi as nat, at2.0) == contract_of(d, q, at2.0));
    assert(event_on_devices(d.plans[qi].frame, contract_of(d, qi as nat, at.0).events[at.1]));
    assert(event_on_devices(d.plans[qi].frame, contract_of(d, qi as nat, at2.0).events[at2.1]));
}

} // verus!
