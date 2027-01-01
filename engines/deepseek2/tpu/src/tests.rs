//! What the target serves, and that every other model is refused before a plan is made.
use crate::published::{is_published, published};
use crate::{OnMesh, MAX_PAGES, PAGE_ROWS, PARTS, STAND_INS};
use coral_model_deepseek2::DeepSeek;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::TokenFamily;

/// The published settings that Coral reads (`std/models/configs/README.md`).
const LITE: &str = include_str!("../../../../std/models/configs/deepseek_v2_lite.config.json");

fn reader(text: &str) -> ConfigReader {
    read_config(text.as_bytes()).expect("config.json")
}

#[test]
fn the_published_model_is_the_one_served() {
    assert_eq!(is_published(reader(LITE)), Ok(()));
}

/// Each row: what is replaced in the file, by what, and what the refusal names.
#[test]
fn a_model_of_other_sizes_is_refused_by_what_differs() {
    let rows = [
        (
            "\"num_hidden_layers\":27",
            "\"num_hidden_layers\":26",
            "26 layers",
        ),
        (
            "\"intermediate_size\":10944",
            "\"intermediate_size\":10936",
            "10936 inside a dense",
        ),
        (
            "\"n_routed_experts\":64",
            "\"n_routed_experts\":72",
            "72 experts",
        ),
        (
            "\"num_experts_per_tok\":6",
            "\"num_experts_per_tok\":8",
            "8 experts a token",
        ),
        (
            "\"vocab_size\":102400",
            "\"vocab_size\":102408",
            "vocabulary 102408",
        ),
        ("\"bfloat16\"", "\"float32\"", "number format 1"),
    ];
    for (old, new, named) in rows {
        assert!(LITE.contains(old), "{old}");
        let said = is_published(reader(&LITE.replacen(old, new, 1))).expect_err("another model");
        assert!(said.contains(named), "{new}: {said}");
    }
    assert_eq!(published().layers, 27);
}

/// The mesh changes the room of a position, one node chooses where a token comes from, and the
/// angles come from a table of every position that a text may have; nothing else of the model is
/// another.
#[test]
fn a_position_takes_the_room_of_the_pool() {
    let (own, here) = (DeepSeek.read(reader(LITE)), OnMesh.read(reader(LITE)));
    let (own, here) = (own.expect("a model"), here.expect("a model"));
    assert_eq!(
        own.graph.nodes.len() - 2 * 27 + 3 + 1,
        here.graph.nodes.len()
    );
    assert_eq!(here.max_context_tokens, 131_072);
    assert!(here.graph.feeds() && !own.graph.feeds());
    assert!(own.regions.iter().all(|r| r.cell_bytes == 2 * (512 + 64)));
    assert_eq!(here.regions.len(), 27);
    assert!(here.regions.iter().all(|r| r.cell_bytes == 2 * 640));
    // The pages of all layers that lie on one chip.
    let bytes: u64 = here
        .regions
        .iter()
        .map(|r| r.cell_bytes * PAGE_ROWS * MAX_PAGES)
        .sum();
    assert_eq!(bytes / PARTS as u64, 22_649_241_600);
}

#[test]
fn it_lacks_judged_answers_alone_and_its_programs_are_pinned() {
    assert!(STAND_INS.len() == 1 && STAND_INS[0].starts_with("its answers: "));
    assert_ne!(crate::pins_v6e::KERNEL_MANIFESTS, [0; 32]);
}
