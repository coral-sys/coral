//! **What each target's plans are, in short lines**, so that two versions of the tree can be held
//! side by side: `tools/same_plans.sh` runs this program on both and says which targets have other
//! plans. A line names the target, its number of GPUs, a part of what a start builds and a digest
//! of that part. DeepSeek-V4 has one layer of each make here, as in every check of its plans. No
//! GPU runs.
//!
//! Two digests that are the same say that the two values print the same words; one that is another
//! says that something in the part is, and not what.
#![allow(
    clippy::expect_used,
    clippy::print_stdout,
    reason = "a test that is read by its lines, and fails loudly"
)]

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the targets and their plans alone")]
mod as_started;

use as_started::{quick, started, AsStarted, TARGETS};
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::{LaunchWire, UnitWire};
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire};
use coral_planner_lm::merge::{merge, Merging};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_tcb::digest::sha256;
use std::collections::BTreeSet;
use std::fmt::Debug;

/// The first 12 digits of the sum of what `x` prints.
fn sum(x: &impl Debug) -> String {
    let all = sha256(format!("{x:?}").as_bytes());
    all.iter().take(6).map(|b| format!("{b:02x}")).collect()
}

/// The parts of a start's plans, each with its digest: those of the whole deployment, then five of
/// each plan. A unit is told with its contract's digest in the place of its number, so a contract
/// that comes in between moves no other plan.
fn parts(s: &AsStarted) -> Vec<(String, String)> {
    let (p, d) = (&s.plans, &s.plans.deployment);
    let contracts: Vec<String> = d.contracts.iter().map(sum).collect();
    let mut all = vec![
        ("model".to_string(), sum(&s.model)),
        ("graph".to_string(), sum(&d.reference_graph)),
        ("rewrites".to_string(), sum(&d.cert)),
        (
            "policy and devices".to_string(),
            sum(&(&d.policy, &d.devices)),
        ),
        (
            "stores".to_string(),
            sum(&(&p.stores, &p.store_of, &p.regions, &p.unstated)),
        ),
    ];
    for (i, (plan, out)) in d.plans.iter().zip(&p.plans).enumerate() {
        let name = match &out.role {
            PlanRole::Serving(b) => format!("plan {i}, {}x{}", b.requests, b.tokens),
            _ => format!("plan {i}"),
        };
        let units: Vec<(&String, UnitWire)> = plan
            .units
            .iter()
            .map(|u| {
                let contract = &contracts[u.contract.0 as usize];
                let mut u = u.clone();
                u.contract = ContractIxWire(0);
                (contract, u)
            })
            .collect();
        let mut part = |what: &str, sum: String| all.push((format!("{name}, {what}"), sum));
        part("units", sum(&(plan.streams, units)));
        part("facts", sum(&(&plan.entry, &plan.exit, &plan.exit_srcs)));
        part(
            "frame",
            sum(&(&plan.frame, &plan.captured, &out.homes, &out.staged)),
        );
        part("kernels", sum(&out.kernels));
        part(
            "role",
            sum(&(
                &out.role,
                out.has_pick_table,
                out.draft_tokens,
                out.takes_prompts,
            )),
        );
    }
    all
}

/// Each target tells its plans, and none tells two parts by one name: a line that stands twice
/// would be one lost.
#[test]
fn each_target_tells_its_plans() {
    let told = std::thread::scope(|s| {
        let all: Vec<_> = TARGETS
            .iter()
            .map(|(t, text)| {
                s.spawn(move || {
                    let text = quick(text).expect("the model's config");
                    let plans = started(t, &text).expect("the target's plans");
                    let name = format!("{} on {}", t.name, t.config.world.devices);
                    (name, parts(&plans))
                })
            })
            .collect();
        all.into_iter()
            .map(|t| t.join().expect("a target's plans"))
            .collect::<Vec<_>>()
    });
    say(&told);
    assert_eq!(told.len(), TARGETS.len());
}

/// `plans` with neighbouring units merged, whose launches have no digest.
fn merged_by(plans: Plans, far: &dyn Fn(&PlanRole) -> Merging) -> Plans {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    merge(plans, far, &one).expect("a merged plan").plans
}

/// Prints the lines of `told`.
fn say(told: &[(String, Vec<(String, String)>)]) {
    let mut names = BTreeSet::new();
    for (target, parts) in told {
        assert!(parts.len() > 5, "{target}: no plan");
        for (part, sum) in parts {
            assert!(names.insert((target, part)), "{target}: {part} twice");
            println!("TOLD {target}: {part}: {sum}");
        }
    }
}

/// **Gemma 3 27B on the mesh, with pictures**, which no list of targets has: its plans with a unit
/// an operator, and merged as the target has them merged. No program is asked for.
#[test]
fn gemma_with_pictures_on_the_mesh_tells_its_plans() {
    use coral_gemma3_tpu::pictures::{
        kernels_without_picture, picture_merging, picture_plans, PICTURE_PAGES,
    };
    use coral_gemma3_tpu::{KIND, PAGE_ROWS, PARTS, REQUESTS};
    use coral_plan_schema::planned::Placement;
    use coral_plan_schema::token_step::TokenFamily;
    let read = || {
        let text = coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
        coral_test_plans::config(text).expect("the model's config")
    };
    let of = coral_model_gemma3::pictures::Gemma3Pictures.read(read());
    let model = of.expect("the model");
    let at = Placement {
        device_kind: coral_kernel_tpu::catalog::TARGET_V6E.into(),
        backend: KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PICTURE_PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    let kernels = kernels_without_picture();
    let single = picture_plans(read(), &model, &kernels, &at).expect("a unit an operator");
    let merged = picture_plans(read(), &model, &kernels, &at).expect("a unit an operator");
    let merged = merged_by(merged, &picture_merging);
    let told = [("a unit an operator", single), ("merged", merged)].map(|(how, plans)| {
        let model = model.reference.data.clone();
        let name = format!("tpu-gemma3-pictures, {how}");
        (name, parts(&AsStarted { model, plans }))
    });
    say(&told);
}
