//! **Long prompts are read in wide blocks**: a step of more than 512 rows without a picture
//! launches the builds of the attention with 128 rows a block, over the whole request and over the
//! window, and one of fewer rows those with 16.
use coral_kernel_mi210::declared::table_digest_of;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside};
use std::collections::BTreeSet;

#[test]
fn a_long_prompt_without_a_picture_is_read_in_wide_blocks() -> Result<(), String> {
    let p = plans(
        &model(
            &with_layers(2, 2)?,
            TextBeside::ReadsPictures,
            LeafNamed::Named,
        )?,
        PAGES,
    )?;
    let of = |build: &str| table_digest_of(build).ok_or_else(|| format!("no digest of {build}"));
    let narrow = [
        of("uattn_bf16_qh16_kvh8_d128_p16")?,
        of("uattn_bf16_qh16_kvh8_d128_p16_w1024_r32")?,
    ];
    let wide = [
        of("uattn_bf16_qh16_kvh8_d128_p16_m128")?,
        of("uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128")?,
    ];
    let d = &p.deployment;
    let mut seen = BTreeSet::new();
    for (built, plan) in p.plans.iter().zip(&d.plans) {
        let contracts = plan
            .units
            .iter()
            .map(|u| &d.contracts[u.contract.0 as usize]);
        let launches: BTreeSet<&[u8]> = contracts
            .flat_map(|c| &c.events)
            .flat_map(|e| &e.launches)
            .map(|l| l.digest.as_slice())
            .collect();
        let has = |two: &[[u8; 32]; 2]| two.each_ref().map(|d| launches.contains(&d[..]));
        let PlanRole::Serving(c) = built.role else {
            // A step that reads a picture has kernels of its own, and so has the plan that makes
            // one.
            assert_eq!(
                (has(&narrow), has(&wide)),
                ([false; 2], [false; 2]),
                "{:?}",
                built.role
            );
            continue;
        };
        assert_eq!(has(&wide), [c.tokens > 512; 2], "{c:?}: 128 rows a block");
        // Steps of up to 48 rows go by the split pair too.
        if c.tokens > 48 {
            assert_eq!(has(&narrow), [c.tokens <= 512; 2], "{c:?}: 16 rows a block");
            seen.insert(c.tokens);
        }
    }
    assert_eq!(
        seen,
        [64, 128, 192, 256, 512, 1_024, 2_048].into(),
        "every size of a prompt"
    );
    Ok(())
}
