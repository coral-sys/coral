//! Rule::Contract, integer facts at an event's end: an event that states one (`int_post`) has
//! exactly one launch (`exit_facts_single_launch`). A fact of a collective would hold only once
//! every device's part has finished, and the proof that memory still holds a fact reads the finish
//! of one launch.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::ContractIx;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::exit_facts_single_launch;
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// The refusal cause (`site`: the contract; `values`: the event and how many launches it has).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_POST_OF_MANY: &'static str =
    "an event that states an integer fact at its end does not have exactly one launch";

/// Event `e` states no fact at its end, or has one launch.
spec fn event_ok(e: EventData) -> bool {
    e.int_post@.len() > 0 ==> e.launches@.len() == 1
}

/// The events of one contract; `Err` names the first that breaks the rule, and its launches.
fn first_bad_event(k: &ContractData, steps: &mut u64) -> (r: Result<(), (usize, usize)>)
    ensures
        r is Ok ==> forall|j: int| 0 <= j < k.events@.len() ==> event_ok(#[trigger] k.events@[j]),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int| 0 <= x < j ==> event_ok(#[trigger] k.events@[x]),
        decreases k.events@.len() - j,
    {
        count(steps, 1);
        let e = &k.events[j];
        if !e.int_post.is_empty() && e.launches.len() != 1 {
            return Err((j, e.launches.len()));
        }
        j += 1;
    }
    Ok(())
}

/// **Every event of every contract that states a fact at its end has one launch.** Linear in the
/// contracts' events.
pub fn check_posts(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> exit_facts_single_launch(d.den()),
{
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            forall|x: int, j: int|
                0 <= x < c && 0 <= j < d.contracts@[x].events@.len() ==> event_ok(
                    #[trigger] d.contracts@[x].events@[j],
                ),
        decreases d.contracts@.len() - c,
    {
        if let Err((j, launches)) = first_bad_event(&d.contracts[c], steps) {
            let site = Site { contract: Some(ContractIx(c as u64)), ..Site::none() };
            return Err(
                Refusal::Failed {
                    rule: Rule::Contract,
                    cause: CAUSE_POST_OF_MANY,
                    site,
                    values: vec![j as i64, launches as i64],
                },
            );
        }
        c += 1;
    }
    proof {
        lemma_posts(*d);
    }
    Ok(())
}

/// The data's events are the core's.
proof fn lemma_posts(d: DeploymentData)
    requires
        forall|x: int, j: int|
            0 <= x < d.contracts@.len() && 0 <= j < d.contracts@[x].events@.len() ==> event_ok(
                #[trigger] d.contracts@[x].events@[j],
            ),
    ensures
        exit_facts_single_launch(d.den()),
{
    reveal(exit_facts_single_launch);
    reveal(DeploymentData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    let dd = d.den();
    assert forall|c: ContractId, j: int|
        #![trigger dd.contracts[c].events[j]]
        dd.contracts.contains_key(c) && 0 <= j < dd.contracts[c].events.len()
            && dd.contracts[c].events[j].int_post.len()
            > 0 implies dd.contracts[c].events[j].launches.len() == 1 by {
        let e = d.contracts@[c.0 as int].events@[j];
        assert(event_ok(e));
        assert(dd.contracts[c] == d.contracts@[c.0 as int].den());
        assert(dd.contracts[c].events[j] == e.den());
        assert(e.den().int_post.len() == e.int_post@.len() && e.den().launches.len()
            == e.launches@.len());
    }
}

} // verus!
