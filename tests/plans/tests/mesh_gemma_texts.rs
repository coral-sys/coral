//! **The text of each program that a step of Gemma 3 27B runs on a mesh of chips**, eight ranks and
//! one program a step. The whole model's are held to the kernel library's table, which has them.
//! `CORAL_GEMMA_LAYERS=<n>`: the first `n` layers, of which every second sees the whole text.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "../support/mesh_rank_texts.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_rank_texts;
#[path = "../support/mesh_texts.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_texts;

/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;

use coral_gemma3_tpu::{
    kernels_of, plans_that_choose, FedGemma, KIND, PAGES, PAGE_ROWS, PARTS, REQUESTS, STEP_SIZES,
};
use coral_kernel_tpu::catalog::{HeadChoice, TARGET_V6E};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::Plans;
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use mesh_texts::{
    asked_of_the_check, count, count_merged, listed, merged, norms_of, rows_of_made_numbers, Mesh,
};

/// How the names of its attention's kernels begin.
const KERNELS: &[&str] = &["attend_paged_h4g2d128_", "attend_paged_read_h4g2d128_"];

/// The published model, or its first layers.
fn model() -> TokenModel {
    let mut text = TWENTY_SEVEN_B.to_string();
    if let Ok(layers) = std::env::var("CORAL_GEMMA_LAYERS") {
        let (all, pattern) = ("\"num_hidden_layers\": 62", "\"sliding_window_pattern\": 6");
        assert!(text.contains(all) && text.contains(pattern), "{text}");
        text = text.replace(all, &format!("\"num_hidden_layers\": {layers}"));
        text = text.replace(pattern, "\"sliding_window_pattern\": 2");
    }
    let read = config(&text).expect("a config");
    FedGemma.read(read).unwrap_or_else(|e| panic!("{e:?}"))
}

/// Its plans with a unit an operator, on the mesh's own contracts, whose tokens are chosen by the
/// sampler, or with `CORAL_GEMMA_GREEDY` as the largest logit alone.
fn plans() -> Plans {
    let at = Placement {
        device_kind: TARGET_V6E.into(),
        backend: KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    let kernels = kernels_of(STEP_SIZES);
    let choice = match std::env::var_os("CORAL_GEMMA_GREEDY") {
        Some(_) => HeadChoice::Greedy,
        None => HeadChoice::Sampled,
    };
    plans_that_choose(choice, &model(), &kernels, &at).unwrap_or_else(|e| panic!("{e}"))
}

fn mesh() -> Mesh {
    Mesh {
        plans: plans(),
        launched: listed,
        chips: KIND.target(),
        norms: norms_of("tpu-gemma3"),
    }
}

/// The one planted fault of the start's data check that no merged program of this form has a place
/// for: a new result over an argument that is only read and has its shape. Without the feed the
/// steps of 32 and 64 rows had the place, eight new arrays of tokens beside three arguments of
/// their shape. With it they write their picks into the array of kept ones, in place, as the pools.
/// The other steps' only new results are the rows for the head, and no argument is such rows. Any
/// other fault without a place stays wrong.
const NOWHERE: &str = "a result over an argument, by the contract too: 0 refused of 0";

/// What is wrong with a count, but the fault without a place.
fn but_nowhere(wrong: Vec<String>) -> Vec<String> {
    let mut wrong = wrong;
    wrong.retain(|w| !w.ends_with(NOWHERE));
    wrong
}

/// What is wrong with a count of programs that no target serves, so that the library's table does
/// not know them.
fn but_the_table(wrong: Vec<String>) -> Vec<String> {
    let of_the_table = [
        "the table has",
        "table says other",
        "table with their",
        "runs alone",
    ];
    let is = |w: &String| !of_the_table.iter().any(|t| w.contains(t));
    but_nowhere(wrong).into_iter().filter(is).collect()
}

/// No row of its table of codecs is of numbers that are made of an element.
#[test]
fn no_row_is_of_made_numbers() {
    assert_eq!(rows_of_made_numbers(&plans()), Vec::<String>::new());
}

#[test]
#[ignore = "a trial: run it with --ignored and CORAL_MESH_TEXTS set"]
fn a_step_is_one_text() {
    let now = merged(plans(), &|_| Merging::WholeStep);
    println!("GEMMA merged");
    // The first layers alone are nobody's programs.
    let target = match std::env::var_os("CORAL_GEMMA_LAYERS") {
        Some(_) => None,
        None => Some("tpu-gemma3"),
    };
    let wrong = count_merged(&mesh(), &now, "Gemma", KERNELS, target);
    assert_eq!(but_nowhere(wrong), Vec::<String>::new());
}

/// The same steps and each operator by itself, with plain operations alone: what simulated chips
/// can hold against each other.
#[test]
#[ignore = "a trial: run it with --ignored and CORAL_MESH_TEXTS set"]
fn a_step_and_its_operators_by_plain_operations() {
    let mesh = mesh();
    let now = merged(plans(), &|_| Merging::WholeStep);
    let mut wrong = count_merged(&mesh, &now, "GemmaPlain", &[], None);
    wrong.extend(count(&mesh, "GemmaPlain", &[]));
    assert_eq!(but_the_table(wrong), Vec::<String>::new());
}

/// Which units the proved check takes, and why not the others.
#[test]
#[ignore = "a count: run it with --ignored"]
fn the_check_is_asked() {
    let now = merged(plans(), &|_| Merging::WholeStep);
    asked_of_the_check(&mesh(), &now, "Gemma", KERNELS);
}
