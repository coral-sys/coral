//! The MI210's Gemma 3 target on the tiny model, from the command line: `coral pin` makes both
//! tables of angles, and `coral serve` comes to the first thing that is missing, which is a kernel.
//! The published model's start is tested in `engines/gemma3/mi210`.
use coral_server_command::{run, CLEAN, REFUSED};
use coral_server_startup::{Application, Card, Listed};
use coral_gemma3_mi210::MI210_GEMMA3;
use coral_test_plans::authors::gemma3::CONFIG;
use std::path::Path;

/// The target, but that it finds two GPUs without looking, and has 1 TiB of host memory whatever
/// this machine has.
const TARGET: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 2, all: 2 }),
        host_memory: || Some(1 << 40),
        nodes_memory: || None,
        card_memory: || None,
        ..MI210_GEMMA3.card
    },
    ..MI210_GEMMA3
};

/// `coral` with `words` on [`TARGET`]: its exit code, and what it printed.
fn coral(words: &[&str]) -> (i32, String) {
    let (args, mut out) = (
        words.iter().map(|w| w.to_string()).collect::<Vec<_>>(),
        vec![],
    );
    let code = run(&args, &[&TARGET], &mut out).expect("written");
    (code, String::from_utf8(out).expect("text"))
}

/// **The tiny model's start is refused at the plan builder, by the operator that no kernel of the
/// MI210 covers**: the row of its embedding, of which the first GPU has rows 0 to 16 of 32, each of
/// 24 numbers. The MI210's kernels for Gemma 3 are for the sizes of the 27B alone.
#[test]
fn the_tiny_models_start_stops_at_the_first_kernel_that_is_missing() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("mi210-gemma3-target");
    // `coral pin` leaves a table that is there as it is, and an earlier run left one.
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("emptied");
    }
    std::fs::create_dir_all(&dir).expect("a directory");
    std::fs::write(dir.join("config.json"), CONFIG).expect("written");
    let (at, none) = (dir.to_str().expect("a path of text"), dir.join("none"));
    let (code, said) = coral(&["pin", TARGET.name, at]);
    assert_eq!(code, CLEAN, "{said}");
    let tables = std::fs::read(dir.join("rope.safetensors")).expect("the tables' file");
    let header = String::from_utf8_lossy(&tables);
    for table in [
        "rope.cos_sin.sliding_attention",
        "rope.cos_sin.full_attention",
    ] {
        assert!(
            header.contains(&format!(r#""{table}":{{"dtype":"F32","shape":[64,8]"#)),
            "{table}"
        );
    }
    let none = none.to_str().expect("a path of text");
    let mut words = vec![
        "serve",
        TARGET.name,
        at,
        "127.0.0.1:0",
        "--unverified-test-build",
        "--gpus",
        "0,1",
    ];
    for option in ["--kernels", "--objects", "--rocm", "--lt-root"] {
        words.extend([option, none]);
    }
    let (code, said) = coral(&words);
    assert_eq!(code, REFUSED, "{said}");
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with(
            "coral serve mi210-gemma3: refused: plan builder: Select { class: 0, at: 0, "
        ),
        "{last}"
    );
    assert!(
        last.contains("Uncovered")
            && last.contains(r#"op: "coral/lookup-rows", words: [1, 16, 24, 0]"#),
        "{last}"
    );
}
