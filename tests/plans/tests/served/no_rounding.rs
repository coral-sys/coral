//! **The tables of operators that Llama's and Gemma's plans have on a TPU name none that
//! rounds in groups** (`names_no_rounding`, which is proved to read that off a table). So the line
//! of the emitted texts' statement that leaves out such a row for DeepSeek-V4 leaves out nothing of
//! these two, nor of DeepSeek-V2-Lite: of each of their plans it asks what it asks of a drawn
//! token alone (`a_table_without_them_leaves_out_draws_alone`, std/lowerings/stablehlo). V4's own
//! table names one.
use crate::served_plans::as_started::TARGETS;
use crate::served_plans::{started_once, the};
use coral_cli::{DEEPSEEK4_ON_TPU, GEMMA_ON_TPU, LLAMA_ON_TPU_V6E};
use coral_gemma3_tpu::{plans, PAGES};
use coral_lowering_stablehlo::checked::roundings::names_no_rounding;
use coral_plan_schema::data::RegisteredSpecWire;
use coral_server_startup::{Application, Card, Listed, Options};

const GEMMA: &[u8] = include_bytes!("../../../../std/models/configs/gemma3_27b.config.json");

/// Gemma's target, which finds its mesh without looking and has enough host memory whatever this
/// machine has: it is not listed yet, so no start of it is asked.
const GEMMA_TARGET: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 1, all: 1 }),
        host_memory: || Some(1 << 40),
        ..GEMMA_ON_TPU.card
    },
    ..GEMMA_ON_TPU
};

fn gemmas_table() -> Result<Vec<RegisteredSpecWire>, String> {
    let options = Options::default();
    let sizing = GEMMA_TARGET.sizing(GEMMA, &options, None)?;
    let at = sizing.placement(PAGES[0], false)?;
    Ok(plans(&sizing.model, &sizing.catalog, &at)?
        .deployment
        .policy
        .ops)
}

/// Each target's table, by the target's name.
fn tables() -> Result<Vec<(&'static str, Vec<RegisteredSpecWire>)>, String> {
    let mut all = vec![(GEMMA_ON_TPU.name, gemmas_table()?)];
    for (target, config) in TARGETS.iter().filter(|(t, _)| t.name.contains("tpu")) {
        let built = started_once(the(target)?, config)?;
        all.push((target.name, built.plans.deployment.policy.ops.clone()));
    }
    Ok(all)
}

/// Each target's but DeepSeek-V4's, which has to name one. Planted: a row of each of the four in
/// each other table, as its last.
#[test]
fn no_served_plan_on_a_tpu_but_v4s_rounds_in_groups() -> Result<(), String> {
    let all = tables()?;
    let names: Vec<&str> = all.iter().map(|(name, _)| *name).collect();
    for model in [LLAMA_ON_TPU_V6E, GEMMA_ON_TPU, DEEPSEEK4_ON_TPU].map(|t| t.name) {
        assert!(names.contains(&model), "{model} is not asked: {names:?}");
    }
    for (name, ops) in all {
        assert!(ops.len() > 5, "{name}: {} operators", ops.len());
        if name == DEEPSEEK4_ON_TPU.name {
            assert!(!names_no_rounding(&ops), "{name} names none that rounds");
            continue;
        }
        assert!(
            names_no_rounding(&ops),
            "{name} has an operator that rounds"
        );
        for id in [
            "coral/quant-mx",
            "coral/mx-codes",
            "coral/mx-scales",
            "coral/rounded-experts-and-product",
        ] {
            let mut planted = ops.clone();
            planted.push(RegisteredSpecWire {
                id: id.into(),
                ..ops[0].clone()
            });
            assert!(!names_no_rounding(&planted), "{name}: {id} passes");
        }
    }
    Ok(())
}
