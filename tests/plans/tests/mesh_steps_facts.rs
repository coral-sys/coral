//! **The blocks that the host writes for the models on TPU chips say what the launches ask**: every
//! fact of every launch of a serving plan, asked of real steps (`support/steps_facts.rs`), for the
//! targets as they are served and for Gemma's step as one unit. No program runs.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_kernel_tpu::pools::{v6e, MAX_LEN};
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_planner_lm::plan::Plans;
use coral_server_startup::Application;
use coral_test_plans::libraries::{LmCodecs, LmLibrary, V4Codecs, V4Library};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_test_plans::read::ReadPlans;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "this test asks for the targets on a TPU")]
mod as_started;
#[path = "mesh/gemma_on_mesh.rs"]
#[allow(dead_code, reason = "this test asks for some step sizes")]
mod gemma_on_mesh;
#[path = "support/written.rs"]
mod written;
#[path = "support/families.rs"]
mod families;
#[path = "support/steps_facts.rs"]
mod steps_facts;
use steps_facts::{one_unit, serving, steps, Opened};

/// Asks each serving plan of `p`, whose request slots have `units` units for states, for texts of
/// at most `longest` positions.
fn ask(name: &str, p: Plans, units: usize, longest: usize) -> Vec<String> {
    ask_with::<LmLibrary, LmCodecs>(name, p, units, longest)
}

/// The same for a server with library `L` and the number formats `C`.
fn ask_with<L: SessionLibrary, C: CodecList>(
    name: &str,
    p: Plans,
    units: usize,
    longest: usize,
) -> Vec<String> {
    let p = ReadPlans::from(p);
    let plans = serving(&p);
    assert!(!plans.is_empty(), "{name}: no plan serves");
    let one = |(q, requests, tokens)| -> Result<(), String> {
        let of = format!("{name}, {requests} requests and {tokens} rows");
        let plan = Opened::of::<L, C>(&p, q, units).map_err(|e| format!("{of}: {e}"))?;
        plan.ask_all(&of, &steps((requests, tokens), longest))?;
        plan.by_dice(&of, (requests, tokens), longest, 40)
    };
    plans.into_iter().filter_map(|x| one(x).err()).collect()
}

/// The first and the last of `sizes`.
fn ends(sizes: &[BatchBucketWire]) -> [BatchBucketWire; 2] {
    [sizes[0], sizes[sizes.len() - 1]]
}

/// How many states a store of `target` has, number 0 among them, or 0 where it has no such store.
fn states_of(target: &Application) -> usize {
    target
        .config
        .world
        .recurrent_states
        .map_or(0, |n| n as usize)
}

#[test]
fn the_targets_as_they_are_served() -> Result<(), String> {
    let (mut wrong, mut asked) = (vec![], 0);
    for (target, text) in as_started::TARGETS {
        if !target.name.starts_with("tpu") {
            continue;
        }
        // DeepSeek-V4 with a layer of each kind: its tables are the same for all layers.
        let p = as_started::started(target, &as_started::quick(text)?)?;
        let longest = match target.name {
            "tpu-v6e" => v6e::MAX_LEN,
            _ => MAX_LEN,
        };
        let states = states_of(target);
        wrong.extend(match target.name {
            "tpu-deepseek4" => {
                ask_with::<V4Library, V4Codecs>(target.name, p.plans, states, longest)
            }
            _ => ask(target.name, p.plans, states, longest),
        });
        asked += 1;
    }
    assert!(asked >= 3, "{asked} targets");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[test]
fn gemmas_step_as_one_unit() {
    let sizes = ends(coral_gemma3_tpu::STEP_SIZES);
    let p = one_unit(gemma_on_mesh::plans_of(&gemma_on_mesh::model(), &sizes));
    let wrong = ask("Gemma, one unit", p, 0, v6e::MAX_LEN);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
