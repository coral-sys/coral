//! The models beside Llama with the edge ([`Fed`]), at their published sizes: every class of their
//! targets' catalogs has a plan in which the step may take its word on the device, and the plan
//! verifier takes them all. Without it nothing of it is there.
use super::{computing, feed_ports, has_the_feed, links, samples_and_leaves, DeviceSetup, SLOTS};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_gemma3_mi210::kernels;
use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans, LAST_PICKS};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::plugin::links::check_links;
use coral_plan_ir::word_join::check_join_apart;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::kernel::{KernelCatalogWire, KernelEntryWire, BatchBucketWire};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use coral_test_plans::config;
use coral_test_plans::fed::Fed;
use coral_test_plans::llama::{placement, EIGHT_B};
use coral_test_plans::read::checked;

/// The kernels of its server.
fn catalog(of: Fed) -> KernelCatalogWire {
    match of {
        Fed::DeepSeek => (H100_DEEPSEEK.catalog)(),
        Fed::Qwen36 => (coral_qwen36_h100::H100_QWEN36.catalog)(),
        Fed::Qwen36Fp8 => (H100_QWEN36_FP8.catalog)(),
        Fed::Gemma3 => kernels::text(),
    }
}

/// The classes, and the plans of the model, with the edge where `feed`, as the plan verifier took
/// them.
fn taken(of: Fed, feed: bool) -> Result<(DeviceSetup, DeploymentData, Plans), String> {
    let (model, kernels) = (of.model(feed)?, catalog(of));
    let plans = of.plans(&model, &kernels)?;
    let (d, m) = (checked(&plans.deployment), model_of(model.reference.data));
    let refusal = match of {
        Fed::Qwen36Fp8 => verify_plan::<Fp8Library>(&m, &d).err(),
        _ => verify_plan::<LmLibrary>(&m, &d).err(),
    };
    assert_eq!(refusal, None, "{of:?}, feed {feed}");
    let classes = kernels
        .classes_on(of.gpus())
        .ok_or("a list for so many GPUs")?
        .to_vec();
    // One part a GPU, each with an entry for every request of a record.
    let kept = of.gpus() * SLOTS * 8;
    Ok((
        DeviceSetup {
            kernels,
            kind: ("", ""),
            gpus: of.gpus(),
            classes,
            slots: SLOTS,
            kept,
        },
        d,
        plans,
    ))
}

/// Each class has its plan, in which one unit a GPU joins the word, apart from all else; each
/// leaves its picks for the next record, whatever its class, and a session finds the table of the
/// join for every row of the class.
fn every_class_feeds(of: Fed) -> Result<(), String> {
    let (on, d, plans) = taken(of, true)?;
    has_the_feed(&d, &plans, &on);
    samples_and_leaves(&d, &plans, &on);
    let l = links(&d);
    assert_eq!(
        (
            check_links(&d.reference_graph, &l),
            check_join_apart(&d, &l)
        ),
        (Ok(()), Ok(())),
        "{of:?}"
    );
    let join = l.feed.as_ref().ok_or("the rule has no feed edge")?.join.0;
    assert_eq!(
        computing(&d, join).len(),
        on.gpus as usize * on.classes.len()
    );
    let mut classes: Vec<BatchBucketWire> = vec![];
    for (q, out) in plans.plans.iter().enumerate() {
        let PlanRole::Serving(class) = out.role else {
            continue;
        };
        let places = open_places(&d, q, &mut 0).map_err(|e| format!("{of:?}, plan {q}: {e:?}"))?;
        let rows = places.feed.ok_or("no table of the join")?.tokens;
        assert_eq!(u64::from(rows), class.tokens, "{of:?}, {class:?}");
        classes.push(class);
    }
    assert_eq!(classes, on.classes, "{of:?}");
    println!(
        "{of:?}: {} plans, {:?}",
        classes.len(),
        classes
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect::<Vec<_>>()
    );
    Ok(())
}

/// Nothing of it is in the plans of the model as its `config.json` is read.
fn off_has_none(of: Fed) -> Result<(), String> {
    let (_, d, plans) = taken(of, false)?;
    assert!(
        feed_ports(&d).is_empty() && links(&d).feed.is_none(),
        "{of:?}"
    );
    let named = |h: &Home| *h == Home::Shared(LAST_PICKS.into());
    assert!(
        !plans
            .plans
            .iter()
            .any(|p| p.homes.iter().any(|(_, h, _)| named(h))),
        "{of:?}"
    );
    Ok(())
}

#[test]
fn every_plan_of_deepseek_can_feed() -> Result<(), String> {
    every_class_feeds(Fed::DeepSeek)?;
    off_has_none(Fed::DeepSeek)
}

#[test]
fn every_plan_of_qwen36_can_feed() -> Result<(), String> {
    every_class_feeds(Fed::Qwen36)?;
    off_has_none(Fed::Qwen36)
}

#[test]
fn every_plan_of_qwen36_in_fp8_can_feed() -> Result<(), String> {
    every_class_feeds(Fed::Qwen36Fp8)?;
    off_has_none(Fed::Qwen36Fp8)
}

#[test]
fn every_plan_of_gemma_3_can_feed() -> Result<(), String> {
    every_class_feeds(Fed::Gemma3)
}

/// Apart from the test before it: each checks the plans of all 62 layers, the longest work of this
/// file.
#[test]
fn no_plan_of_gemma_3_as_read_has_a_feed() -> Result<(), String> {
    off_has_none(Fed::Gemma3)
}

/// Planted: a catalog whose kernel for the word leaves out the largest class. The builder refuses
/// the plans by that class; a catalog without the kernel gives none at all.
#[test]
fn a_class_without_the_kernel_of_the_token_is_refused() -> Result<(), String> {
    for of in [Fed::DeepSeek, Fed::Qwen36, Fed::Qwen36Fp8, Fed::Gemma3] {
        let model = of.model(true)?;
        let mut kernels = catalog(of);
        let feeds = |e: &&mut KernelEntryWire| {
            e.covers.ops.len() == 1 && e.covers.ops[0].op == "coral/feed-word"
        };
        let largest = kernels.batch_buckets[0]
            .buckets
            .iter()
            .map(|c| c.tokens)
            .max()
            .ok_or("a class")?;
        let entry = kernels
            .entries
            .iter_mut()
            .find(feeds)
            .ok_or("no kernel of the word")?;
        entry.covers.buckets.retain(|c| c.tokens != largest);
        let why = of
            .plans(&model, &kernels)
            .err()
            .ok_or("plans without the kernel")?;
        assert!(
            why.contains("Uncovered") && why.contains(&format!("tokens: {largest}")),
            "{of:?}: {why}"
        );
    }
    Ok(())
}

/// Llama's plans are those of the model that is given, on one GPU and on two: with the edge a unit
/// a GPU and class takes the word, without it none does. A target that read the configuration again
/// would lose the edge without a word.
#[test]
fn llamas_plans_are_those_of_the_model_given() -> Result<(), String> {
    let plain = Llama31
        .read(config(EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let kernels = coral_test_plans::llama::catalog();
    for gpus in [1, 2] {
        let feeds = |m: &TokenModel| -> Result<usize, String> {
            let plans = coral_test_plans::llama::plans_at(m, &kernels, &placement(gpus))?;
            Ok(feed_ports(&checked(&plans.deployment)).len())
        };
        let classes = kernels
            .classes_on(gpus)
            .ok_or("a list for so many GPUs")?
            .len();
        assert_eq!(
            (feeds(&plain)?, feeds(&plain.clone().fed()?)?),
            (0, classes * gpus as usize)
        );
    }
    Ok(())
}
