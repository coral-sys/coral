//! **Why the copies of a deployment stay on the steps' queue** (`kept_from_it`): each condition
//! that verified startup asks before they get one of their own
//! (`opened_plans::copy_stream_eligible`), asked by itself with each plan's own tables, also after
//! another has failed. A server whose plans fail one is slower, and verified startup names only the
//! first that fails (`CopyStreamRefusal`): this names each.
use coral_runtime_execution::session::names::plan_takes::open_kind;
use coral_runtime_execution::session::names::concurrent_page_copies::{
    check_concurrent_page_copies, check_names_no_page,
};
use coral_runtime_execution::session::names::concurrent_state_copies::{check_states, StateBuffer};
use coral_runtime_execution::session::opened_plans::blocks::check_blocks;
use coral_runtime_execution::session::opened_plans::copy_stream_eligible::check_copy_stream;
use coral_runtime_execution::session::opened_plans::kept_apart::check_apart;
use coral_runtime_execution::session::opened_plans::left::places_and_left;
use coral_runtime_execution::session::opened_plans::stays::CopyStreamRefusal;
use coral_runtime_execution::session::opened_plans::states_named_by_record::state_buffers;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::frame_names::kind::{
    has_no_batched_request, runs_last_step, InvocationKind,
};
use coral_runtime_table_checks::served_list::{cells_of_stores, named_of};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::record_open_stores::open_stores;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_ir::data::DeploymentData;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_plan_dataflow::stores::KeepsStores;
use std::fmt::Debug;

/// So many threads share the plans.
const THREADS: usize = 4;

/// Each condition that fails, with the plan it is of. None: the copies have a queue of their own.
///
/// # Errors
/// A plan does not open as far as its tables.
pub fn kept_from_it<L: SessionLibrary>(
    p: &Plans,
    d: &DeploymentData,
) -> Result<Vec<String>, String> {
    kept_with::<L>(p, d, |_| {}, |_| true)
}

/// The same, after `edit` changed what is said of each buffer that keeps states, to see what
/// refuses a wrong one. Of the plans that do not copy, only those that `deep` picks are asked plan
/// by plan; those questions take nearly all of the time, so several threads share the plans. The
/// kind of every plan, and what is asked of all plans together, is asked all the same.
///
/// # Errors
/// A plan does not open as far as its tables.
pub fn kept_with<L: SessionLibrary>(
    p: &Plans,
    d: &DeploymentData,
    edit: impl Fn(&mut StateBuffer),
    deep: impl Fn(usize) -> bool + Sync,
) -> Result<Vec<String>, String> {
    let text = |e: &dyn Debug| format!("{e:?}");
    let (names, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).map_err(|e| text(&e))?;
    let keys = check_key_forms(d, &names, &t, &mut 0)
        .map_err(|e| text(&e))?
        .parts;
    let load = p
        .plans
        .iter()
        .position(|x| x.role == PlanRole::Load)
        .ok_or("no load plan")?;
    let cells = cells_of_stores::<<L as SessionLibrary>::Kinds>(d, &keys);
    let caches = caches_of(d, &mut 0).map_err(|e| text(&e))?;
    let mut recurrent_states =
        state_buffers::<<L as SessionLibrary>::Kinds>(d, &mut 0).ok_or("a state of no store")?;
    recurrent_states.iter_mut().for_each(edit);
    let mut kinds = vec![];
    for (q, plan) in d.plans.iter().enumerate() {
        let one = runs_last_step(plan).ok_or("of no kind")?;
        kinds.push(open_kind(d, &keys, q, load, one).map_err(|e| text(&e))?);
    }
    let of_plan = |q: usize| -> Result<Vec<String>, String> {
        let (of, kind, mut said) = (format!("plan {q}, {:?}", p.plans[q].role), kinds[q], vec![]);
        match kind {
            InvocationKind::Copies => {
                if let Err(unit) = check_blocks(d, q) {
                    said.push(format!(
                        "{of}: unit {unit} copies no whole unit that a fact names"
                    ));
                }
            }
            _ if !deep(q) => {}
            _ => {
                let proposes = kind == InvocationKind::Proposes;
                if proposes && !check_names_no_page(d, q, &caches) {
                    said.push(format!(
                        "{of}: {}",
                        CopyStreamRefusal::Proposes { plan: q }.refusal_name()
                    ));
                }
                let gives = !matches!(kind, InvocationKind::TakesValue);
                let places = places_and_left::<<L as KeepsStores>::Stores>(
                    d,
                    q,
                    gives,
                    &mut CopyChains::of_plan(d, q),
                    &mut 0,
                )
                .map_err(|e| text(&e))?;
                let named = named_of::<<L as SessionLibrary>::Kinds>(d, &keys, q, &cells);
                let places = open_stores(
                    d,
                    q,
                    places,
                    named,
                    keys.token_count_param,
                    &mut CopyChains::of_plan(d, q),
                    &mut 0,
                )
                .map_err(|e| text(&e))?;
                // A pass may have tables of its own rows beside: it is asked for the kept pages
                // alone, above.
                if !proposes {
                    if places.cells.len() > 1 {
                        said.push(format!(
                            "{of}: {}",
                            CopyStreamRefusal::Stores { plan: q }.refusal_name()
                        ));
                    }
                    if has_no_batched_request(kind) && !places.cells.is_empty() {
                        said.push(format!("{of}: a table of pages, and no row of a request"));
                    }
                    if !check_concurrent_page_copies(d, q, &places, &caches) {
                        said.push(format!(
                            "{of}: it reads a pool in another way than by its own tables"
                        ));
                    }
                }
                // The states are asked of each plan that does not copy, a pass too. Startup asks
                // for all of them at once: here each by itself, so that a refusal names its buffer.
                let before = said.len();
                for b in &recurrent_states {
                    if !check_states(d, q, &places, std::slice::from_ref(b)) {
                        said.push(format!(
                            "{of}: it reads or writes store {} in buffer {} in another way than by its own words",
                            b.store, b.buf.0
                        ));
                    }
                }
                if check_states(d, q, &places, &recurrent_states) != (said.len() == before) {
                    said.push(format!(
                        "{of}: all buffers of states at once have another answer than each alone"
                    ));
                }
            }
        }
        Ok(said)
    };
    // Each thread takes every `THREADS`th plan, since neighbouring plans cost much the same.
    let some = |first: usize| -> Result<Vec<(usize, Vec<String>)>, String> {
        (first..kinds.len())
            .step_by(THREADS)
            .map(|q| Ok((q, of_plan(q)?)))
            .collect()
    };
    let parts = std::thread::scope(|s| {
        let threads: Vec<_> = (0..THREADS)
            .map(|first| s.spawn(move || some(first)))
            .collect();
        let ended = threads
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
        ended.collect::<Result<Vec<_>, String>>()
    })?;
    let mut of_plans = parts.concat();
    of_plans.sort_by_key(|(q, _)| *q);
    let mut said: Vec<String> = of_plans.into_iter().flat_map(|(_, said)| said).collect();
    if !check_apart::<<L as SessionLibrary>::Kinds>(d, &mut 0) {
        said.push("a kept buffer has no place of its own".to_string());
    }
    if let Err(why) = check_copy_stream(d, &kinds) {
        said.push(why.refusal_name().to_string());
    }
    Ok(said)
}
