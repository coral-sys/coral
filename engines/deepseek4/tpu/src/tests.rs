//! What the target takes and refuses before a chip is there.
use super::*;
use coral_kernel_tpu::catalog::faults_ranks_v4;
use coral_plan_schema::config::{model_for, ConfigValue, ModelError};
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{PromptForm, TokenFamily, TokenModel};
use coral_server_startup::Options;

/// The published configurations of V4-Flash and of Qwen 3.6.
const PUBLISHED: &[u8] =
    include_bytes!("../../../../std/models/configs/deepseek_v4_flash.config.json");
const QWEN: &[u8] = include_bytes!("../../../../std/models/configs/qwen36_35b_a3b.config.json");
const TARGET: Application = tpu_deepseek4();

/// The model that `config` describes, as a start reads it: by its kind, then whole.
fn model(config: &[u8]) -> Result<TokenModel, ModelError> {
    let source = read_config(config).map_err(|e| ModelError::Missing(format!("{e:?}")))?;
    model_for(&[&MODEL], &mut source.clone())?;
    MODEL.read(source)
}

/// **The published checkpoint is read, its prompts in pieces and each step's token from the step
/// before, and another model is refused** by the
/// key that tells it apart.
#[test]
fn it_reads_the_published_checkpoint_and_no_other() -> Result<(), ModelError> {
    let m = model(PUBLISHED)?;
    assert_eq!(m.prompt, PromptForm::Pieces);
    assert!(m.stores.iter().all(|s| s.cells.is_none()), "a state");
    assert_eq!(m.graph.fed().len(), 1, "one token of the step before");
    let refused = model(QWEN).err();
    let kind = |e: &ModelError| matches!(e, ModelError::Unsupported(key, ConfigValue::Text(_)) if key == "model_type");
    assert!(refused.as_ref().is_some_and(kind), "{refused:?}");
    Ok(())
}

/// **A start counts the pages for which the programs are made**, in all three stores, and eight
/// ranks on the one device. Another number of pages, and kept ones for texts that begin alike, are
/// refused by their numbers before a kernel is looked for.
#[test]
fn a_start_gives_the_three_stores_their_pages() -> Result<(), String> {
    let options = Options::default();
    let sizing = TARGET.sizing(PUBLISHED, &options, None)?;
    let at = sizing.placement(PAGES[0], false)?;
    assert_eq!(at.pages, PAGES);
    assert_eq!(at.devices, vec![1; PARTS]);
    assert_eq!((at.slots, at.recurrent_states), (REQUESTS, None));
    let said = |pages: &[u64], slots| {
        let mut other = at.clone();
        (other.pages, other.slots) = (pages.to_vec(), slots);
        let made = served_plans(&sizing.model, &sizing.catalog, &other);
        made.err().unwrap_or_default()
    };
    let [entries, window, _] = PAGES;
    let made = format!("made for stores of {PAGES:?} pages");
    for other in [
        vec![entries / 2, window, window],
        vec![entries, window - 1, window - 1],
        vec![entries, window],
    ] {
        assert!(said(&other, REQUESTS).contains(&made), "{other:?}");
    }
    assert!(said(&PAGES, 64).contains("made for 32 requests"));
    Ok(())
}

/// Each row of its catalog gives a contract, for the two step sizes of the target and no other.
#[test]
fn every_row_of_its_catalog_is_a_contract() {
    assert_eq!(faults_ranks_v4(crate::STEP_SIZES), Vec::<String>::new());
    let all = catalog();
    let sizes = all.batch_buckets.iter().flat_map(|b| &b.buckets);
    assert!(sizes.eq(STEP_SIZES));
    assert!(!all.entries.is_empty());
}

/// A build that is not for tests starts nothing from it, and it says so of itself first.
#[test]
fn it_says_first_that_it_is_unverified() {
    assert_eq!(TARGET.name, "tpu-deepseek4");
    assert!(TARGET.stand_ins[0].starts_with("unverified: "));
}
