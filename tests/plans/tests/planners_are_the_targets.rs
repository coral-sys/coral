//! **The planner that the tests ask is the target's own**: for each served target the plans that
//! its `Application::plans` gives a start are those of the function that `planner_of` names, in
//! every field, and the start takes the planner's word on them. Without this a test over the
//! planner's roles and homes could be of other plans than the served ones. For the two smallest
//! steps of a target without a drafter: which function makes the plans shows in any of them.
#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the programs that share this file ask different things of it"
)]
mod as_started;

use coral_plan_schema::planned::PlanPurpose;
use coral_server_startup::Application;

fn same(targets: Vec<(&Application, String)>) -> Result<(), String> {
    let one = |target: &Application, config: &str| {
        let (start, own) = as_started::both_ways(target, config)?;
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
        coral_server_startup::check_uses(&start.deployment, &start.uses).map(drop)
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
    assert_eq!(
        targets.len(),
        3,
        "Qwen3.6's FP8 checkpoint, DeepSeek-V2-Lite and DeepSeek-V4"
    );
    same(targets)
}
