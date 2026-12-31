//! **What a start says of the states that can stay for chats, held against the store that keeps
//! them.** `states_aside` of the boot crate counts by the plans' sizes how many places are set
//! aside for the steps of a record that may not count, for the start's line and for whether there
//! is a prefix cache at all. The engine's store counts it by the plans' own data and sets as many
//! aside.
use coral_runtime_table_checks::store_driver::RequestStore;
use coral_runtime_table_checks::store_served::StorePlaced;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_server_startup::states_aside;
use coral_test_plans::start::sizes;
use coral_test_plans::read::ReadPlans;

/// The states that the store of `p` sets aside beside one for each request that it has room for, of
/// `units` in all, number 0 being nobody's. Refused: a start counts otherwise.
pub fn set_aside(p: &ReadPlans, units: u64) -> Result<u64, String> {
    let d = &p.deployment;
    let (names, tables) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).map_err(|e| format!("{e:?}"))?;
    let keys = check_key_forms(d, &names, &tables, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .parts;
    let store = <KeptStates as StorePlaced>::open(d, &keys).ok_or("no store of states")?;
    let room = store.places().ok_or("a store without a number of places")?;
    let (store, start) = (
        units - 1 - room,
        states_aside(&sizes(&p.built).map_err(|e| format!("{e:?}"))?),
    );
    if store == start {
        Ok(store)
    } else {
        Err(format!(
            "the store sets {store} states aside, a start says {start}"
        ))
    }
}
