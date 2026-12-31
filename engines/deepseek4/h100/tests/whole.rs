//! **All 43 layers of DeepSeek-V4 on four GPUs.** Each test takes over a minute, so
//! `coral-main-daily` runs them (`ci/ignored_tests.tsv`). `src/tests.rs` tests the same with 5
//! layers at each change.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use builds::{launched, opened, without_a_build};
use coral_deepseek4_h100::{GPUS, H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS, LINES};
use start::{first, start_of, FLAG, NO_LOOK, NO_LOOK_DRAFTS, PUBLISHED};

#[path = "support/builds.rs"]
mod builds;
#[path = "support/start.rs"]
mod start;

/// **The plans of all 43 layers for four GPUs are built from V4's own contracts and fit the
/// cards**: the start gets as far as the card's files and is refused at the first, which is
/// missing.
#[test]
#[ignore = "over a minute: coral-main-daily runs it"]
fn the_whole_model_has_plans_for_four_gpus() -> std::io::Result<()> {
    let said = start_of(
        &NO_LOOK,
        "whole",
        PUBLISHED,
        None,
        &["--gpus", "0,1,2,3", FLAG],
    )?;
    let last = said.lines().last().unwrap_or_default();
    println!("{said}\nV4 LACKS, all layers on four GPUs: {last}");
    assert!(
        said.contains("h100-deepseek4: 27 plans for 4 GPUs, 35840 pages of 128 rows"),
        "{last}"
    );
    assert!(last.contains("/none"), "{last}");
    Ok(())
}

/// **The same with the drafter.**
#[test]
#[ignore = "over a minute: coral-main-daily runs it"]
fn the_whole_model_with_its_drafter_has_plans_for_four_gpus() -> std::io::Result<()> {
    let said = start_of(
        &NO_LOOK_DRAFTS,
        "whole-drafts",
        PUBLISHED,
        None,
        &["--gpus", "0,1,2,3", FLAG],
    )?;
    let last = said.lines().last().unwrap_or_default();
    println!("{said}\nV4 LACKS, all layers and the drafter on four GPUs: {last}");
    assert!(
        said.contains(" plans for 4 GPUs, 35840 pages of 128 rows"),
        "{last}"
    );
    assert!(last.contains("/none"), "{last}");
    Ok(())
}

/// **All 43 layers with the drafter launch the same kernels as 5 layers do, with the same row
/// counts and block sizes**, and startup has a build for each.
#[test]
#[ignore = "over a minute: coral-main-daily runs it"]
fn the_whole_model_launches_what_five_layers_do() -> Result<(), String> {
    let (whole, few) = (launched(PUBLISHED)?, launched(&first(5))?);
    println!(
        "V4 WHOLE: {} launches by rows or block, {} of five layers",
        whole.len(),
        few.len()
    );
    let (more, less) = (
        whole.difference(&few).collect::<Vec<_>>(),
        few.difference(&whole).collect::<Vec<_>>(),
    );
    assert!(
        more.is_empty() && less.is_empty(),
        "only of all: {more:?}; only of five: {less:?}"
    );
    let lacks = without_a_build(&whole, &opened());
    assert!(lacks.is_empty(), "{lacks:?}");
    Ok(())
}
