//! **The plans of the real Gemma 3 27B on two MI210s**, for steps of 1, 2, 3, 4, 8, 12, 24 and 32
//! rows, those for draft tokens of up to 48, and prompts of up to 64, 128, 256, 512, 1,024, 2,048
//! and 2,432 rows in a record of up to 32 requests, with a store of its own for the 52
//! sliding-window layers: the builder makes them from the MI210's contracts at width 5,376, and the
//! plan verifier takes them, on a CPU. Nothing runs on a GPU, and each kernel is declared to be
//! what the plans say.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

#[path = "../support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;
mod by_input;
mod faults;
mod kept_reads;
mod offload_plans;
mod window;

use coral_gemma3_mi210::kernels;
use coral_kernel_mi210::catalog::faults as catalog_faults;
use coral_test_plans::contracts::runs_kernel;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::PlanIx;
use coral_plan_ir::refusal::Refusal;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_tcb::digest::sha256;
use coral_test_plans::gemma3_27b::{plans_of, two_layers, whole, JUDGED, PAGES, TWENTY_SEVEN_B};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, made_up, read};
use std::collections::{BTreeMap, BTreeSet};

/// What the plan verifier says against `d`, the plans of the model in `text`.
fn refusal_of(text: &str, d: &DeploymentData) -> Result<Option<Refusal>, String> {
    let model = read::model(&JUDGED, config(text)?)?;
    Ok(verify_plan::<LmLibrary>(&model, d).err())
}

/// The catalog would leave out the entry of a row with a fault, without a word.
#[test]
fn no_row_of_the_catalog_has_a_fault() {
    assert_eq!(catalog_faults(), Vec::<String>::new());
}

#[test]
fn two_layers_are_accepted() -> Result<(), String> {
    let text = two_layers()?;
    let p = plans_of(&text, &kernels::text(), PAGES)?;
    for (built, plan) in p.plans.iter().zip(&p.deployment.plans) {
        println!(
            "{:?}: {} units, {:#?}",
            built.role,
            plan.units.len(),
            built.kernels
        );
    }
    assert_eq!(refusal_of(&text, &p.deployment)?, None);
    Ok(())
}

/// A contract that runs a kernel.
struct Needed<'a> {
    entry: &'a str,
    /// The classes that run it, each as (requests, rows).
    classes: BTreeSet<(u64, u64)>,
}

/// The contracts of `p` that run a kernel, by the digest of what they say.
fn needed(p: &ReadPlans) -> Result<BTreeMap<[u8; 32], Needed<'_>>, String> {
    let (d, mut needed) = (&p.deployment, BTreeMap::<_, Needed>::new());
    for (q, (built, plan)) in p.plans.iter().zip(&d.plans).enumerate() {
        let PlanRole::Serving(class) = built.role else {
            continue;
        };
        let mut entries = built.kernels.iter();
        // Every kernel unit has its entry; the digest is that of its contract, which many layers
        // share.
        let mut seen = BTreeSet::new();
        for k in plan.units.iter().map(|u| u.contract.0) {
            let c = &d.contracts[k as usize];
            if !runs_kernel(d, c) {
                continue;
            }
            let entry = entries
                .next()
                .ok_or("more kernel units than entries")?
                .as_str();
            if !seen.insert((k, entry)) {
                continue;
            }
            let digest = sha256(&key_bytes(d, PlanIx(q as u64), c).ok_or("no key")?);
            let of = needed.entry(digest).or_insert(Needed {
                entry,
                classes: BTreeSet::new(),
            });
            assert_eq!(of.entry, entry, "two entries of one contract");
            of.classes.insert((class.requests, class.tokens));
        }
        assert_eq!(entries.next(), None, "an entry without a kernel unit");
    }
    Ok(needed)
}

/// All 62 layers of `p`, under each of its `classes` classes. With each contract declared the
/// deployment is certified; with none it is refused for that alone.
fn accepted(p: &ReadPlans, classes: usize) -> Result<(), String> {
    let model = read::model(&JUDGED, config(TWENTY_SEVEN_B)?)?;
    assert_eq!(
        p.plans
            .iter()
            .filter(|p| matches!(p.role, PlanRole::Serving(_)))
            .count(),
        classes
    );
    let made_up::DeploymentAnswers { plans, declared } =
        made_up::lacks_only_declarations::<LmLibrary<made_up::Kernels>>(&model, &p.deployment)?;
    assert_eq!(
        plans, None,
        "verify_plan on the plans of all 62 layers under every class"
    );
    assert_eq!(declared?, None, "with each contract declared");
    Ok(())
}

#[test]
fn all_62_layers_are_accepted_under_every_class() -> Result<(), String> {
    accepted(whole()?, 23)
}

/// **The plans run 372 contracts**, each for the sizes that share it. A step of one row a request
/// and the one for draft tokens of as many rows share the 13 that see the rows alone: the one has 7
/// of its own, the other, which has a request less, 8. The steps with fewer picks than a full
/// record of requests with six rows each have 21 of their own. From 256 rows on every step has room
/// for the 192 picks of such a record, so 3 contracts, which see the picks alone, are of all five;
/// each has 18 of its own.
#[test]
fn the_plans_run_372_contracts() -> Result<(), String> {
    let all = needed(whole()?)?;
    let mut shared_by = BTreeMap::<Vec<(u64, u64)>, usize>::new();
    for (digest, of) in &all {
        let hex = digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let at: Vec<String> = of
            .classes
            .iter()
            .map(|(requests, rows)| format!("{requests}x{rows}"))
            .collect();
        println!("RUNS {} {} {hex}", at.join(","), of.entry);
        *shared_by
            .entry(of.classes.iter().copied().collect())
            .or_default() += 1;
    }
    let beside_drafts = [2, 3, 4, 8, 12, 24, 32].map(|n| {
        let (words, drafts) = ((n, n), (n - 1, n));
        [
            (vec![words], 7),
            (vec![drafts], 8),
            (vec![drafts, words], 13),
        ]
    });
    let few_picks = [48, 64, 128].map(|n| (vec![(32, n)], 21));
    let prompts = [(256, 18), (512, 18), (1024, 18), (2048, 18), (2432, 18)]
        .map(|(n, own)| (vec![(32, n)], own));
    let all_picks = (
        vec![(32, 256), (32, 512), (32, 1024), (32, 2048), (32, 2432)],
        3,
    );
    let want = beside_drafts
        .into_iter()
        .flatten()
        .chain(few_picks)
        .chain(prompts);
    assert_eq!(
        shared_by,
        want.chain([(vec![(1, 1)], 20), all_picks]).collect()
    );
    assert_eq!(all.len(), 372);
    Ok(())
}

/// Planted: a class of 768 rows in the list, which no contract is served at, though each has a
/// build for so many rows. It is refused by its place.
#[test]
fn a_class_of_the_list_that_no_kernel_covers_is_refused() -> Result<(), String> {
    let mut c = kernels::text();
    let list = &mut c.batch_buckets[0].buckets;
    let at = list
        .iter()
        .position(|b| b.tokens == 1024)
        .ok_or("no class of 1,024 rows")?;
    list[at] = BatchBucketWire {
        tokens: 768,
        ..list[at]
    };
    let why = plans_of(&two_layers()?, &c, PAGES)
        .err()
        .ok_or("plans of a class that no kernel covers")?;
    assert!(
        why.contains(&format!("Select {{ class: {at},")) && why.contains("Uncovered"),
        "{why}"
    );
    assert!(why.contains("tokens: 768"), "{why}");
    Ok(())
}
