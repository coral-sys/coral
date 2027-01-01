//! **What the H100's startup asks of the plans of Qwen3.6-35B-A3B and DeepSeek-V4-Flash** (compiled
//! only with `--cfg coral_fake_driver`): each kernel and each product that they launch is taken, by
//! its own committed file. No GPU is opened, and nothing is launched. DeepSeek-V4-Flash's plans are
//! for four GPUs, and its index has a kernel that is made for one number of pages. That every
//! target's kernels are taken is asked in tests/plans, `h100_kernels_asked`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_gpu::backend::marks::asked_of;
use coral_backend_gpu::table::kernel_digest;
use coral_server_scheduling_policy::{WindowPoolSizing, Window};
use coral_qwen36_h100::H100_QWEN36;
use coral_plan_schema::planned::Placement;
use coral_deepseek4_h100::{CLASSES, GPUS, H100_DEEPSEEK4, LONGEST, PAGE_ROWS};
use coral_fake_driver::h100::{plans_of as small_plans_of, qwen36_fp8_speculative};
use coral_test_plans::qwen36_h100::{plans_of, with_classes_up_to, PAGES, PUBLISHED};
use coral_test_plans::read::{checked, ReadPlans};
use coral_test_plans::h100_files::{kernels_of, products_of};
use coral_test_plans::{config, h100::placement};
use std::collections::BTreeSet;

/// The shared memory of an H100's block, in bytes.
const MOST_SHARED: u32 = 232_448;
/// The most blocks of a cluster on an H100.
const MOST_TOGETHER: u32 = 8;

/// **Startup takes each kernel and each product of the plans**, for the class of 2 requests and for
/// 2, 4 and 8. Two of the kernels, the norms, could start early (`pdl wait-first`) and are launched
/// as any other. Planted: one of them that needs a cluster is refused by its name, and without its
/// file its launch is.
#[test]
fn startup_takes_every_kernel_of_the_plans() -> Result<(), String> {
    for most in [2, 8] {
        let plans = plans_of(
            PUBLISHED,
            &with_classes_up_to(most, (H100_QWEN36.catalog)()),
            PAGES,
        )?;
        let d = &plans.deployment;
        let (mut kernels, products) = (kernels_of(d)?, products_of(d)?);
        assert_eq!(
            asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER),
            Ok(())
        );
        let early: BTreeSet<_> = kernels
            .iter()
            .filter(|k| k.pdl.is_some())
            .map(|k| k.manifest.clone())
            .collect();
        println!(
            "{} kernels and {} products, could start early: {early:?}",
            kernels.len(),
            products.len()
        );
        let norms = [
            "fi_cute_fused_add_rmsnorm_wb1_bf16_h2048.manifest",
            "fi_cute_rmsnorm_wb1_bf16_h2048.manifest",
        ];
        assert_eq!(early, norms.map(String::from).into());
        let at = kernels
            .iter()
            .position(|k| k.manifest == norms[1])
            .ok_or("the norm")?;
        kernels[at].cluster = [2, 1, 1];
        let why = asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER)
            .err()
            .ok_or("a kernel in a cluster is taken for one without")?;
        assert!(
            why.contains("no file that was opened has the code of a launch"),
            "the launch digest has the cluster in it: {why}"
        );
        kernels.remove(at);
        let why = asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER)
            .err()
            .ok_or("a launch without its file is taken")?;
        assert!(
            why.contains("no file that was opened has the code of a launch"),
            "{why}"
        );
    }
    Ok(())
}

/// **The small Qwen3.6 that a start on the fake GPU takes has plans**, for as many states as its
/// target says. The comparing program (`graph_order_h100_qwen36`) is built by hand alone, so a
/// target that asked for more states than the small model gave stopped it unseen.
#[test]
fn the_small_model_on_the_fake_gpu_has_plans() {
    coral_fake_driver::h100::qwen36().expect("the small Qwen3.6");
}

/// **Startup takes the plans whose prompts go in by steps of 512 and of 2,048 rows**, FlashInfer's
/// gated delta rule among their kernels: it stores its outputs through a tensor map of rows, heads
/// and numbers. Planted: a contract that says the same bytes with one coordinate for the heads and
/// the numbers is refused.
#[test]
fn startup_takes_the_kernels_of_prompts_in_pieces() -> Result<(), String> {
    const RULE: &str = "fi_gdn_prefill_rows_bf16.manifest";
    const HEADS: (i64, i64) = (32, 128);
    let mut plans = plans_of(PUBLISHED, &(H100_QWEN36.catalog)(), PAGES)?;
    let d = &mut plans.deployment;
    let (kernels, products) = (kernels_of(d)?, products_of(d)?);
    let rule = kernels
        .iter()
        .find(|k| k.manifest == RULE)
        .and_then(kernel_digest)
        .ok_or("no plan launches the rule")?;
    assert_eq!(
        asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER),
        Ok(())
    );
    let events = d.contracts.iter_mut().flat_map(|c| &mut c.events);
    let mut joined = 0;
    for v in events
        .filter(|e| e.launches.iter().any(|l| l.digest == rule))
        .flat_map(|e| &mut e.writes)
    {
        if let [_, heads, numbers] = &mut v.bounds[..] {
            if (heads.constant, numbers.constant) == HEADS {
                (heads.constant, numbers.constant) = (1, HEADS.0 * HEADS.1);
                joined += 1;
            }
        }
    }
    assert!(joined > 0, "no write has the heads apart");
    let why = asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER)
        .err()
        .ok_or("a write without the heads is taken")?;
    assert!(
        why.starts_with(RULE) && why.contains("writes are not shown to cover"),
        "{why}"
    );
    Ok(())
}

/// **Startup takes the plans whose prompts go in beside requests with draft tokens**, in FP8 with
/// draft tokens, of the small model: there the rule stores what a piece's rows read into scratch of
/// the contract, through the same map of rows, heads and numbers. Planted: that scratch written
/// with one coordinate for the heads and the numbers is refused.
#[test]
fn startup_takes_the_kernels_of_prompts_beside_draft_tokens() -> Result<(), String> {
    const RULE: &str = "fi_gdn_prefill_rows_bf16.manifest";
    const DRAFT_RULE: &str = "gdn_mtp_post_conv_f32_vh2_silu_split1.manifest";
    const HEADS: (i64, i64) = (32, 128);
    let d = &mut checked(&small_plans_of(&qwen36_fp8_speculative()?)?.deployment);
    let (kernels, products) = (kernels_of(d)?, products_of(d)?);
    let digest = |name: &str| {
        kernels
            .iter()
            .find(|k| k.manifest == name)
            .and_then(kernel_digest)
    };
    let (rule, draft_rule) = (
        digest(RULE).ok_or("no plan launches the rule")?,
        digest(DRAFT_RULE).ok_or("nor the one over draft tokens")?,
    );
    assert_eq!(
        asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER),
        Ok(())
    );
    // Of one contract with both: the pieces beside the draft tokens.
    let has = |e: &[Vec<Vec<u8>>], x: &Vec<u8>| e.iter().flatten().any(|l| l == x);
    let mut joined = 0;
    for c in &mut d.contracts {
        let launched: Vec<Vec<Vec<u8>>> = c
            .events
            .iter()
            .map(|e| e.launches.iter().map(|l| l.digest.to_vec()).collect())
            .collect();
        if !(has(&launched, &rule.to_vec()) && has(&launched, &draft_rule.to_vec())) {
            continue;
        }
        for v in c
            .events
            .iter_mut()
            .filter(|e| e.launches.iter().any(|l| l.digest == rule))
            .flat_map(|e| &mut e.writes)
        {
            if let [_, heads, numbers] = &mut v.bounds[..] {
                if (heads.constant, numbers.constant) == HEADS {
                    (heads.constant, numbers.constant) = (1, HEADS.0 * HEADS.1);
                    joined += 1;
                }
            }
        }
    }
    assert!(
        joined > 0,
        "no write of a step with both has the heads apart"
    );
    let why = asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER)
        .err()
        .ok_or("a write without the heads is taken")?;
    assert!(
        why.starts_with(RULE) && why.contains("writes are not shown to cover"),
        "{why}"
    );
    Ok(())
}

/// DeepSeek-V4-Flash's plans, of the first five layers, which have each kind, as its target makes
/// them over a store of `pages` pages that keeps every step.
fn v4_plans(pages: u64) -> Result<ReadPlans, String> {
    const V4: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");
    let (head, rest) = V4.split_once("\"compress_ratios\": [").ok_or("no ratios")?;
    let (ratios, tail) = rest.split_once(']').ok_or("no end of the ratios")?;
    let few = ratios.split(',').take(5).collect::<Vec<_>>().join(",");
    let text = format!("{head}\"compress_ratios\": [{few}]{tail}")
        .replace("\"num_hidden_layers\": 43", "\"num_hidden_layers\": 5");
    let read = || config(&text).expect("JSON");
    let model = H100_DEEPSEEK4
        .model
        .read(read())
        .map_err(|e| format!("{e:?}"))?;
    // The stores behind a window keep 128 steps.
    let small = |n: u64| u32::try_from(n).map_err(|e| format!("{n}: {e}"));
    let steps = small(CLASSES.iter().map(|c| c.tokens).max().ok_or("no class")?)?;
    let load = WindowPoolSizing {
        request_slots: 32,
        places: small(LONGEST)?,
        ahead: 1,
        batches: 1,
        steps,
        kept: 0,
    };
    let mut stores =
        vec![Window::sized(128, small(PAGE_ROWS)?, load).pages.into(); model.stores.len()];
    stores[0] = pages;
    let one = placement(pages);
    let devices = (one.devices[0]..).take(GPUS).collect();
    let at = Placement {
        devices,
        rows_per_page: PAGE_ROWS,
        pages: stores,
        ..one
    };
    let plans = coral_deepseek4_h100::plans(read(), &model, &(H100_DEEPSEEK4.catalog)(), &at);
    plans.map(ReadPlans::from).map_err(|e| format!("{e:?}"))
}

/// **A store with fewer pages than the index's scorer is made for is refused before a GPU opens.**
/// Its two tensor maps end at the last page of the target's own store, and its contract is made for
/// that number, so the plan verifier takes the plans over any store; what refuses them is that a
/// map has to lie in its buffer.
#[test]
fn the_opening_refuses_the_index_over_a_shorter_store() -> Result<(), String> {
    const SCORER: &str = "v4_index_score_h64_p32.manifest";
    let own = H100_DEEPSEEK4.config.world.max_pages.unwrap_or(0) * GPUS as u64;
    let mut said = Vec::new();
    for pages in [own, 24_576] {
        let d = v4_plans(pages)?.deployment;
        let (kernels, products) = (kernels_of(&d)?, products_of(&d)?);
        assert!(
            kernels.iter().any(|k| k.manifest == SCORER),
            "no plan over {pages} pages has the scorer"
        );
        said.push(asked_of(
            &kernels,
            &products,
            &d,
            MOST_SHARED,
            MOST_TOGETHER,
        ));
    }
    assert_eq!(said[0], Ok(()), "the target's own {own} pages");
    let why = said[1]
        .as_ref()
        .err()
        .ok_or("a store of 24,576 pages is taken")?;
    println!("24,576 pages: {why}");
    assert!(
        why.starts_with(SCORER) && why.contains("a buffer is not shown to hold the whole box"),
        "{why}"
    );
    Ok(())
}
