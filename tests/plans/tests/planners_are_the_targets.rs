//! **The planner that the tests ask is the target's own**: for each served target the plans that
//! its `Application::plans` gives a start are those of the function that `planner_of` names, in
//! every field, and the start takes the planner's word on them. Without this a test over the
//! planner's roles and homes could be of other plans than the served ones. For the two smallest
//! steps of a target without a drafter: which function makes the plans shows in any of them.
//!
//! And of each target's plans: one that is said to take a row more than it has room for is refused
//! by its number, since the scheduler goes by that word alone.
#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the programs that share this file ask different things of it"
)]
mod as_started;

use coral_plan_schema::planned::PlanPurpose;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::Application;

/// Plants in each plan that takes a step, one after the other, the word that it takes a row more,
/// and gives how many were refused for it. A plan with draft tokens is refused before that, since
/// a row without an output leaves its drafts no room: it is asked again without drafts, so that
/// the rows themselves are what refuses it.
fn a_row_more_is_refused(own: &mut Plans) -> Result<usize, String> {
    let mut refused = 0;
    for q in 0..own.plans.len() {
        let (right, drafts) = (own.plans[q].role.clone(), own.plans[q].draft_tokens);
        let (PlanRole::Serving(size) | PlanRole::Using(size)) = &mut own.plans[q].role else {
            continue;
        };
        size.tokens += 1;
        let rows = size.tokens;
        let mut why = own.uses().err().unwrap_or_default();
        if drafts > 0 && why.contains(&format!("DraftTokens {{ plan: {q},")) {
            own.plans[q].draft_tokens = 0;
            why = own.uses().err().unwrap_or_default();
        }
        if !why.starts_with(&format!("plan {q} is said to take {rows} rows")) {
            return Err(format!("plan {q} with a row more is not refused: {why:?}"));
        }
        own.plans[q].role = right;
        own.plans[q].draft_tokens = drafts;
        refused += 1;
    }
    Ok(refused)
}

fn same(targets: Vec<(&Application, String)>) -> Result<(), String> {
    let one = |target: &Application, config: &str| {
        let (start, mut own) = as_started::both_ways(target, config)?;
        if start.deployment != own.deployment || start.uses != own.uses()? {
            return Err("the start gets other plans than those of `planner_of`".to_string());
        }
        // A step of a language model's plan may be one of a prompt or one behind it.
        for (q, (u, out)) in start.uses.plans.iter().zip(&own.plans).enumerate() {
            if let PlanPurpose::Steps(l) | PlanPurpose::StepsWithAuxiliaryInput(l) = u.purpose {
                let said = (l.takes_prompts, l.takes_answers);
                if said != (out.takes_prompts, true) {
                    return Err(format!("plan {q} takes prompts and answers: {said:?}"));
                }
            }
        }
        coral_server_startup::check_uses(&start.deployment, &start.uses)?;
        // A pool whose memory lies in parts gives out its free pages from each in turn. One target
        // has such a pool, an eighth of it on each chip: every other gives them in the order of one
        // part.
        let parts: Vec<u64> = own.stores.iter().map(|s| s.parts).collect();
        let due = if target.name == "tpu-deepseek2" { 8 } else { 1 };
        println!("{}: the parts of its pools {parts:?}", target.name);
        if parts.is_empty() || parts.iter().any(|n| *n != due) {
            return Err(format!(
                "its pools lie in {parts:?} parts, and not in {due}"
            ));
        }
        let refused = a_row_more_is_refused(&mut own)?;
        println!("{}: {refused} plans with a row more, refused", target.name);
        if refused == 0 {
            return Err("no plan takes a step".to_string());
        }
        Ok(())
    };
    let wrong: Vec<_> = targets
        .iter()
        .filter_map(|(target, config)| {
            let why = one(target, config).err()?;
            Some(format!("{}: {why}", target.name))
        })
        .collect();
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

#[test]
fn on_the_mi210() -> Result<(), String> {
    same(as_started::on_card("mi210")?)
}

/// The targets on the TPU whose programs are of whole steps, by the beginnings of their names. They
/// have no quick form, and the bar has half a minute for a file: they are asked once a day.
const WHOLE_STEPS: [&str; 2] = ["tpu-gemma3", "tpu-deepseek4"];

/// The targets on the TPU that `of` begins the name of; or, without one, those that no name of
/// [`WHOLE_STEPS`] does.
fn of_the_tpu(of: Option<&str>) -> Vec<(&'static Application, String)> {
    let whole = |name: &str| WHOLE_STEPS.iter().any(|w| name.starts_with(w));
    let all = as_started::TARGETS.iter().filter(|(t, _)| {
        t.name.starts_with("tpu") && of.map_or(!whole(t.name), |of| t.name.starts_with(of))
    });
    all.map(|(t, text)| (*t, (*text).to_string())).collect()
}

#[test]
fn on_the_tpu() -> Result<(), String> {
    let all = of_the_tpu(None);
    let later = WHOLE_STEPS.iter().flat_map(|w| of_the_tpu(Some(w)));
    let asked: Vec<_> = all.iter().cloned().chain(later).collect();
    let asked: Vec<&str> = asked.iter().map(|(t, _)| t.name).collect();
    as_started::none_left_out("tpu", &asked)?;
    same(all)
}

/// Gemma 3's two have 62 layers.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn gemma_on_the_tpu() -> Result<(), String> {
    let all = of_the_tpu(Some("tpu-gemma3"));
    assert_eq!(all.len(), 2, "Gemma 3 with pictures and without");
    same(all)
}

/// DeepSeek-V4's has 43 layers.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn deepseek4_on_the_tpu() -> Result<(), String> {
    let all = of_the_tpu(Some("tpu-deepseek4"));
    assert_eq!(all.len(), 1, "DeepSeek-V4 on the mesh");
    same(all)
}

#[test]
fn on_the_h100() -> Result<(), String> {
    let mut targets = as_started::on_card("h100")?;
    targets.retain(|(t, _)| !as_started::has_a_drafter(t));
    same(targets)
}

#[test]
fn on_the_h100_with_a_drafter() -> Result<(), String> {
    let mut targets = as_started::on_card("h100")?;
    targets.retain(|(t, _)| as_started::has_a_drafter(t));
    let mut names: Vec<_> = targets.iter().map(|(t, _)| t.name).collect();
    let mut all = as_started::WITH_A_DRAFTER;
    names.sort_unstable();
    all.sort_unstable();
    assert_eq!(names, all);
    same(targets)
}
