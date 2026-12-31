//! **What a plan's exit facts state about its record's own batch tokens is an output or what one
//! kind of state leaves** (`exits_claimed`).
//!
//! An exit fact about batch tokens whose address uses no loaded word is an output, except in a plan
//! that computes values, which gives none. `open_places_of` checks its row length and its count
//! (`record_exits`), whatever a kind says of it. A fact whose address uses a word of the record is
//! a state that the record leaves for a later one, such as a recurrent layer's state after the last
//! step of a batched request. The kinds that the library lists say which facts are theirs
//! (`StoreSpec::is_left`), and each fact must belong to exactly one kind. So each exit fact about
//! batch tokens is accounted for.
//!
//! No proof of the session reads this: what a later record finds of a state is stated by the kind
//! (`StoreSpec::kept_by_plans`). The check refuses a plan whose builder and library disagree.
use super::OpenRefusal;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_exits::{placed_plain, batch_token_group},
    record_open::places_opened,
};
use coral_runtime_table_checks::staged_facts::{
    record_check::InvocationPlaces,
    record_exits::{check_placed_plain, batch_token_group_x},
    copy_chains::CopyChains,
    record_open::open_places_of,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_dataflow::stores::StoreList;
use vstd::prelude::*;

verus! {

/// If exit fact `a` is about the record's own batch tokens, its address uses no loaded word, or it
/// is what exactly one kind of `S` leaves.
// verus-lint: allow(no-new-open-spec): one case split over a fact
pub open spec fn exit_claimed<S: StoreList>(a: AssertData) -> bool {
    match a {
        AssertData::Stores { view, target } => batch_token_group(target.group.den())
            ==> placed_plain(view.den()) || S::left_once(a),
        _ => true,
    }
}

/// **Every exit fact of plan `p` about its record's own batch tokens is an output or what exactly
/// one kind of `S` leaves.**
#[verifier::opaque]
pub open spec fn exits_claimed<S: StoreList>(d: DeploymentData, p: int) -> bool {
    forall|y: int|
        0 <= y < d.plans@[p].exit@.len() ==> #[trigger] exit_claimed::<S>(d.plans@[p].exit@[y])
}

/// Decides `exits_claimed`. Refused: the first such fact that belongs to no kind, or to two.
pub fn check_left<S: StoreList>(d: &DeploymentData, p: usize, steps: &mut u64) -> (r: Result<
    (),
    usize,
>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> exits_claimed::<S>(*d, p as int),
{
    let es = &d.plans[p].exit;
    let mut y: usize = 0;
    while y < es.len()
        invariant
            p < d.plans@.len(),
            *es == d.plans@[p as int].exit,
            y <= es@.len(),
            forall|i: int| 0 <= i < y ==> #[trigger] exit_claimed::<S>(es@[i]),
        decreases es@.len() - y,
    {
        if let AssertData::Stores { view, target } = &es[y] {
            if batch_token_group_x(&target.group) && !check_placed_plain(view) && !S::left_once_x(
                &es[y],
                steps,
            ) {
                return Err(y);
            }
        }
        y += 1;
    }
    proof {
        reveal(exits_claimed);
    }
    Ok(())
}

/// **Finds where the tables of plan `p`'s records are, and checks that each exit fact about their
/// batch tokens is accounted for**: `open_places_of` and `check_left`, with verified startup's
/// names for what they refuse. `gives`: its records give outputs.
pub fn places_and_left<S: StoreList>(
    d: &DeploymentData,
    p: usize,
    gives: bool,
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<InvocationPlaces, OpenRefusal>)
    requires
        input_bounds_ok(*d),
        p < d.plans@.len(),
        old(cs).of(*d, p as int),
    ensures
        final(cs).of(*d, p as int),
        r matches Ok(t) ==> places_opened(*d, p as int, t) && t.gives == gives && exits_claimed::<
            S,
        >(*d, p as int),
{
    let places = match open_places_of(d, p, gives, cs, steps) {
        Ok(t) => t,
        Err(why) => return Err(OpenRefusal::Places { plan: p, why }),
    };
    if let Err(fact) = check_left::<S>(d, p, steps) {
        return Err(OpenRefusal::UnclaimedExitFact { plan: p, fact });
    }
    Ok(places)
}

} // verus!
