//! **The text of each program that a step of Gemma 3 27B with pictures runs on a mesh of chips**:
//! the steps without a picture's rows, one program or a body and a head, and those with
//! one, a program a layer. `CORAL_GEMMA_LAYERS=<text>,<encoder>`: so many layers of each;
//! `CORAL_MESH_STEPS=512,512p`: these sizes alone, `p` for one with a picture.
//! `CORAL_GEMMA_GREEDY`: the steps, with a picture and without, take the largest logit alone.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "../support/mesh_rank_texts.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_rank_texts;
#[path = "../support/mesh_texts.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_texts;

/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;

use coral_gemma3_tpu::pictures::{
    kernels_without_picture, picture_merging, picture_plans_that_choose, PICTURE_PAGES,
};
use coral_gemma3_tpu::{KIND, PAGE_ROWS, PARTS, REQUESTS};
use coral_kernel_tpu::catalog::{HeadChoice, TARGET_V6E};
use coral_model_gemma3::pictures::Gemma3Pictures;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::picture_plan::with_layers;
use mesh_texts::{count_merged, listed, merged, norms_of, Mesh};

/// How the names of its attentions' kernels begin.
const READS: &str = "attend_paged_read_h4g2d128_";
const READS_GROUPS: &str = "attend_runs_read_h4g2d128_";

/// The model's configuration, with as many layers as the environment asks for.
fn source() -> ConfigReader {
    let text = std::env::var("CORAL_GEMMA_LAYERS").map_or(TWENTY_SEVEN_B.to_string(), |n| {
        let (text, encoder) = n.split_once(',').expect("two numbers");
        let of = |s: &str| s.parse().expect("a number");
        with_layers(of(text), of(encoder)).expect("a config")
    });
    config(&text).expect("a config")
}

fn model() -> TokenModel {
    Gemma3Pictures
        .read(source())
        .unwrap_or_else(|e| panic!("{e:?}"))
}

fn plans() -> Plans {
    let at = Placement {
        device_kind: TARGET_V6E.into(),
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
    let choice = match std::env::var_os("CORAL_GEMMA_GREEDY") {
        Some(_) => HeadChoice::Greedy,
        None => HeadChoice::Sampled,
    };
    picture_plans_that_choose(choice, source(), &model(), &kernels_without_picture(), &at)
        .unwrap_or_else(|e| panic!("{e}"))
}

#[test]
#[ignore = "writes the texts of the target's programs and holds them to its table: run it with --ignored and CORAL_MESH_TEXTS set"]
fn each_program_of_a_step_is_one_text() {
    let mesh = Mesh {
        plans: plans(),
        launched: listed,
        chips: KIND.target(),
        norms: norms_of("tpu-gemma3-pictures"),
    };
    let now = merged(plans(), &picture_merging);
    let steps = std::env::var("CORAL_MESH_STEPS").unwrap_or("p".into());
    let kernels = if steps.contains('p') {
        &[READS, READS_GROUPS][..]
    } else {
        &[READS]
    };
    // The first layers alone are nobody's programs. All layers' are held to the library's table.
    let target = match std::env::var_os("CORAL_GEMMA_LAYERS") {
        Some(_) => None,
        None => Some("tpu-gemma3-pictures"),
    };
    let wrong = count_merged(&mesh, &now, "GemmaPictures", kernels, target);
    let of_the_table = [
        "the table has",
        "table says other",
        "table with their",
        "runs alone",
    ];
    // Some of the steps alone: a planted fault may find no program among them, and two plans that
    // keep one array may not be there. Asked of all steps at once each is a fault of the test.
    let of_a_part = [
        "planted in 0 programs, 0 of them merged, and no reason why",
        "two plans: no kept array could be asked",
        "no program runs alone, and the longer step has one",
        "two questions of the table with their programs exchanged: refused []",
    ];
    let alone = std::env::var_os("CORAL_MESH_STEPS").is_some();
    let has = |w: &String, all: &[&str]| all.iter().any(|t| w.contains(t));
    let of_nobody = |w: &String| target.is_none() && has(w, &of_the_table);
    let is = |w: &String| !of_nobody(w) && !(alone && has(w, &of_a_part));
    let wrong: Vec<String> = wrong.into_iter().filter(is).collect();
    assert_eq!(wrong, Vec::<String>::new());
}
